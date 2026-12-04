//! Qwen3.8-27B prompt-prefix cache (own copy for this architecture: dense attention KV, 48 GDN states, MTP head KV).
//! After a prompt is prefilled its KV (main + MTP head) is kept in host memory with recurrent-state snapshots at segment
//! boundaries; a later prompt sharing a prefix up to such a boundary restores it and prefills only the rest. Vision
//! requests pass an image-aware key (image pads replaced by hash pseudo-ids) so different images never match.
use super::attn::KvCache;
use super::model::SeqState;
use super::{HD, NKV};
use std::sync::Arc;

pub struct StateSnap { pub b: usize, gdn: Vec<(Vec<u8>, Vec<u8>)> }
impl StateSnap { fn bytes(&self) -> usize { self.gdn.iter().map(|(a, b)| a.len() + b.len()).sum() } }
struct LayerKv { k: Vec<u8>, v: Vec<u8> }
struct Entry { tokens: Vec<u32>, next: u32, kv: Vec<LayerKv>, mtp: LayerKv, mtp_len: usize, snaps: Vec<Arc<StateSnap>>, used: u64 }
pub struct PrefixCache { entries: Vec<Entry>, tick: u64, budget: usize }
static CACHE: crate::prefix::PerEngine<PrefixCache> = crate::prefix::PerEngine::new();

pub fn enable(budget_gb: f64) {
    *CACHE.lock().unwrap() = Some(PrefixCache { entries: vec![], tick: 0, budget: (budget_gb * 1e9) as usize });
    crate::prefix::publish(0, 0, (budget_gb * 1e9) as usize);
}
pub fn disable() { *CACHE.lock().unwrap() = None; }
/// Drop this engine's cache entirely (engine unload).
pub fn forget() { CACHE.forget(); }
pub fn enabled() -> bool { CACHE.lock().unwrap().is_some() }

fn cp(dst: *mut u8, src: *const u8, n: usize) { unsafe { std::ptr::copy_nonoverlapping(src, dst, n) } }

/// Recurrent state right after a prefill segment completed on the GPU (parallel copies: ~150 MB).
pub fn snap_state(st: &SeqState, b: usize) -> StateSnap {
    let srcs: Vec<[(usize, usize); 2]> = st.gdn.iter().map(|g| [(metal_rt::contents_ptr(&g.rec) as usize, metal_rt::buffer_len(&g.rec)),
        (metal_rt::contents_ptr(&g.conv[g.cur]) as usize, metal_rt::buffer_len(&g.conv[g.cur]))]).collect();
    let copy = |(p, n): (usize, usize)| -> Vec<u8> { unsafe { std::slice::from_raw_parts(p as *const u8, n) }.to_vec() };
    let gdn = std::thread::scope(|sc| {
        let hs: Vec<_> = srcs.chunks(srcs.len().div_ceil(12).max(1)).map(|ch| sc.spawn(move || ch.iter().map(|x| (copy(x[0]), copy(x[1]))).collect::<Vec<_>>())).collect();
        hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
    });
    StateSnap { b, gdn }
}

fn kv_to_host(c: &KvCache, len: usize) -> LayerKv {
    let (mut k, mut v) = (vec![0u8; NKV * len * HD * 2], vec![0u8; NKV * len * HD * 2]);
    for h in 0..NKV {
        cp(k[h * len * HD * 2..].as_mut_ptr(), unsafe { metal_rt::contents_ptr(&c.k).add(h * c.cap * HD * 2) }, len * HD * 2);
        cp(v[h * len * HD * 2..].as_mut_ptr(), unsafe { metal_rt::contents_ptr(&c.v).add(h * c.cap * HD * 2) }, len * HD * 2);
    }
    LayerKv { k, v }
}
fn kv_from_host(c: &mut KvCache, l: &LayerKv, len: usize, stored: usize) {
    for h in 0..NKV {
        cp(unsafe { metal_rt::contents_ptr(&c.k).add(h * c.cap * HD * 2) }, l.k[h * stored * HD * 2..].as_ptr(), len * HD * 2);
        cp(unsafe { metal_rt::contents_ptr(&c.v).add(h * c.cap * HD * 2) }, l.v[h * stored * HD * 2..].as_ptr(), len * HD * 2);
    }
    c.len = len;
}

/// Host copy of the MTP head's KV for the first `len` positions (taken right after prefill, before speculation).
pub struct MtpKv(LayerKv, usize);
pub fn mtp_to_host(c: &KvCache) -> MtpKv { MtpKv(kv_to_host(c, c.len), c.len) }

/// Longest reusable boundary for `key`: (entry index, snapshot b < key.len(), snapshots of that entry up to b).
pub fn lookup(key: &[u32]) -> Option<(usize, Arc<StateSnap>, Vec<Arc<StateSnap>>)> {
    let mut g = CACHE.lock().unwrap();
    let pc = g.as_mut()?;
    let mut best: Option<(usize, Arc<StateSnap>)> = None;
    for (ei, e) in pc.entries.iter().enumerate() {
        let lcp = e.tokens.iter().zip(key).take_while(|(a, b)| a == b).count();
        for s in &e.snaps {
            let b = s.b;
            if b >= key.len() || b > lcp || b == 0 || b > e.mtp_len + 1 { continue; }
            let nxt_ok = if b < e.tokens.len() { key[b] == e.tokens[b] } else { key[b] == e.next };
            if !nxt_ok { continue; }
            if best.as_ref().map_or(true, |(_, bs)| b > bs.b) { best = Some((ei, s.clone())); }
        }
    }
    best.map(|(ei, s)| {
        pc.tick += 1; let t = pc.tick; pc.entries[ei].used = t;
        let inh = pc.entries[ei].snaps.iter().filter(|x| x.b <= s.b).cloned().collect();
        (ei, s, inh)
    })
}

/// Restore main KV + recurrent state at snapshot `s` (and the MTP head's KV up to the same position).
pub fn restore(ei: usize, s: &StateSnap, st: &mut SeqState, mtp_kv: Option<&mut KvCache>) {
    let g = CACHE.lock().unwrap();
    let e = &g.as_ref().unwrap().entries[ei];
    let stored = e.tokens.len();
    struct P<T>(T); unsafe impl<T> Send for P<T> {}
    std::thread::scope(|sc| {
        let hs: Vec<_> = st.kv.iter_mut().zip(&e.kv).map(|(c, l)| { let w = P((c, l)); sc.spawn(move || { let w = w; let (c, l) = w.0; kv_from_host(c, l, s.b, stored) }) }).collect();
        for h in hs { h.join().unwrap(); }
    });
    for (gs, (rec, conv)) in st.gdn.iter_mut().zip(&s.gdn) {
        cp(metal_rt::contents_ptr(&gs.rec), rec.as_ptr(), rec.len());
        gs.cur = 0; cp(metal_rt::contents_ptr(&gs.conv[0]), conv.as_ptr(), conv.len());
    }
    if let Some(m) = mtp_kv { let n = s.b.min(e.mtp_len); kv_from_host(m, &e.mtp, n, e.mtp_len); }
}

/// Store a finished prompt (`next` = its first generated token). `mtp` = the MTP KV copy taken after prefill.
pub fn insert(key: &[u32], next: u32, st: &SeqState, mtp: MtpKv, mut snaps: Vec<Arc<StateSnap>>) {
    let mut g = CACHE.lock().unwrap();
    let Some(pc) = g.as_mut() else { return };
    let len = key.len();
    struct P<T>(T); unsafe impl<T> Send for P<T> {}
    let kv: Vec<LayerKv> = std::thread::scope(|sc| {
        let hs: Vec<_> = st.kv.iter().map(|c| { let w = P(c); sc.spawn(move || { let w = w; P(kv_to_host(w.0, len)) }) }).collect();
        hs.into_iter().map(|h| h.join().unwrap().0).collect()
    });
    snaps.sort_by_key(|s| s.b); snaps.dedup_by_key(|s| s.b);
    pc.entries.retain(|e| !(e.tokens.len() <= len && key[..e.tokens.len()] == e.tokens[..]));
    pc.tick += 1;
    pc.entries.push(Entry { tokens: key.to_vec(), next, kv, mtp: mtp.0, mtp_len: mtp.1, snaps, used: pc.tick });
    let size = |e: &Entry| e.kv.iter().map(|l| l.k.len() * 2).sum::<usize>() + e.mtp.k.len() * 2 + e.snaps.iter().map(|s| s.bytes()).sum::<usize>();
    while pc.entries.len() > 1 && pc.entries.iter().map(size).sum::<usize>() > pc.budget {
        let i = pc.entries.iter().enumerate().min_by_key(|(_, e)| e.used).map(|(i, _)| i).unwrap();
        pc.entries.remove(i);
    }
    crate::prefix::publish(pc.entries.len(), pc.entries.iter().map(size).sum(), pc.budget);
}
