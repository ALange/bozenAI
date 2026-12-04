//! Prompt-prefix cache. After a prompt is prefilled, the full KV/indexer state (main + MTP) is copied to host memory together with
//! recurrent (GDN / PLE) state snapshots at several token boundaries. A later prompt that shares a prefix up to such a boundary restores
//! that state and prefills only the remainder. Snapshots are shared between entries through `Arc`.
use crate::attn::{KvCache, HD, NKV};
use crate::model::SeqState;
use std::sync::{Arc, Mutex};

struct S<T>(T);
unsafe impl<T> Send for S<T> {}
impl<T> S<T> { fn get(self) -> T { self.0 } }

pub struct StateSnap { pub b: usize, gdn: Vec<(Vec<u8>, Vec<u8>)>, ple_conv: Vec<u8>, ple_ctx: [i64; 2] }
impl StateSnap {
    fn bytes(&self) -> usize { self.gdn.iter().map(|(a, b)| a.len() + b.len()).sum::<usize>() + self.ple_conv.len() }
}
struct LayerKv { k: Vec<u8>, v: Vec<u8>, raw: Vec<u8>, pooled: Vec<u8> }
struct Entry { tokens: Vec<u32>, next: u32, kv: Vec<LayerKv>, snaps: Vec<Arc<StateSnap>>, used: u64 }
pub struct PrefixCache { entries: Vec<Entry>, tick: u64, budget: usize }

// Id of the engine the current thread serves (0 for the command line / benchmark paths). `serve` runs every loaded model on its own thread and
// gives it a fresh id, so the process-wide prefix caches below keep one cache per engine and two models of one family cannot see each other's state.
thread_local! { static ENGINE_ID: std::cell::Cell<u64> = const { std::cell::Cell::new(0) }; }
pub fn set_engine_id(id: u64) { ENGINE_ID.with(|c| c.set(id)); }
pub fn engine_id() -> u64 { ENGINE_ID.with(|c| c.get()) }

/// A cache slot per engine id with the interface of `Mutex<Option<T>>`: `*CACHE.lock().unwrap() = Some(..)`, `g.as_ref()`, `g.as_mut()`.
pub struct PerEngine<T> { m: Mutex<Vec<(u64, Option<T>)>> }
pub struct Slot<'a, T> { g: std::sync::MutexGuard<'a, Vec<(u64, Option<T>)>>, i: usize }
impl<T> PerEngine<T> {
    pub const fn new() -> Self { Self { m: Mutex::new(Vec::new()) } }
    pub fn lock(&self) -> Result<Slot<'_, T>, std::convert::Infallible> {
        let mut g = self.m.lock().unwrap_or_else(|e| e.into_inner());
        let id = engine_id();
        let i = match g.iter().position(|(k, _)| *k == id) { Some(i) => i, None => { g.push((id, None)); g.len() - 1 } };
        Ok(Slot { g, i })
    }
    /// Remove this engine's slot (its cache is dropped).
    pub fn forget(&self) { let id = engine_id(); self.m.lock().unwrap_or_else(|e| e.into_inner()).retain(|(k, _)| *k != id); }
    /// Every engine's cache (dashboard totals).
    pub fn with_all<R>(&self, f: impl FnOnce(&mut dyn Iterator<Item = &T>) -> R) -> R {
        let g = self.m.lock().unwrap_or_else(|e| e.into_inner());
        f(&mut g.iter().filter_map(|(_, c)| c.as_ref()))
    }
}
impl<T> std::ops::Deref for Slot<'_, T> { type Target = Option<T>; fn deref(&self) -> &Option<T> { &self.g[self.i].1 } }
impl<T> std::ops::DerefMut for Slot<'_, T> { fn deref_mut(&mut self) -> &mut Option<T> { &mut self.g[self.i].1 } }

pub static CACHE: PerEngine<PrefixCache> = PerEngine::new();

pub fn enable(budget_gb: f64) { *CACHE.lock().unwrap() = Some(PrefixCache { entries: vec![], tick: 0, budget: (budget_gb * 1e9) as usize }); }
pub fn disable() { *CACHE.lock().unwrap() = None; }
/// Drop every cached prefix (host copies) and the published usage: called when an engine using this cache is unloaded.
pub fn clear() { CACHE.forget(); *PUBLISHED.lock().unwrap() = None; }
pub fn enabled() -> bool { CACHE.lock().unwrap().is_some() }
/// (entries, bytes held, budget bytes) for the serve dashboard; `None` while the cache is off.
/// Usage published by the other architectures' prefix caches (27B, Inkling 2): (entries, bytes, budget).
static PUBLISHED: Mutex<Option<(usize, usize, usize)>> = Mutex::new(None);
pub fn publish(entries: usize, bytes: usize, budget: usize) { *PUBLISHED.lock().unwrap() = Some((entries, bytes, budget)); }

pub fn usage() -> Option<(usize, usize, usize)> {
    let sum = CACHE.with_all(|it| {
        let mut any = false; let (mut n, mut bytes, mut budget) = (0usize, 0usize, 0usize);
        for pc in it {
            any = true; n += pc.entries.len(); budget += pc.budget;
            bytes += pc.entries.iter().map(|e| e.kv.iter().map(|l| l.k.len() * 2 + l.raw.len() + l.pooled.len()).sum::<usize>()
                + e.snaps.iter().map(|s| s.bytes()).sum::<usize>()).sum::<usize>();
        }
        any.then_some((n, bytes, budget))
    });
    sum.or_else(|| *PUBLISHED.lock().unwrap())
}

fn cp(dst: *mut u8, src: *const u8, n: usize) { unsafe { std::ptr::copy_nonoverlapping(src, dst, n) } }
fn bytes_of(b: &metal_rt::Buffer, n: usize) -> Vec<u8> { metal_rt::read_bytes(b, n).to_vec() }

/// Capture recurrent state at the current position (call right after a prefill segment completed on the GPU).
pub fn snap_state(seq: &SeqState, b: usize) -> StateSnap {
    // ~115 MB of recurrent state: copy the layers on parallel threads (one core cannot saturate memory bandwidth)
    let srcs: Vec<[(usize, usize); 2]> = seq.gdn.iter().map(|g| [(metal_rt::contents_ptr(&g.rec) as usize, metal_rt::buffer_len(&g.rec)),
        (metal_rt::contents_ptr(&g.conv[g.cur]) as usize, metal_rt::buffer_len(&g.conv[g.cur]))]).collect();
    let copy = |(p, n): (usize, usize)| -> Vec<u8> { unsafe { std::slice::from_raw_parts(p as *const u8, n) }.to_vec() };
    let gdn = std::thread::scope(|sc| {
        let hs: Vec<_> = srcs.chunks(srcs.len().div_ceil(12).max(1)).map(|ch| sc.spawn(move || ch.iter().map(|x| (copy(x[0]), copy(x[1]))).collect::<Vec<_>>())).collect();
        hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
    });
    let pc = &seq.ple.conv[seq.ple.cur];
    StateSnap { b, gdn, ple_conv: bytes_of(pc, metal_rt::buffer_len(pc)), ple_ctx: seq.ple.ctx }
}

fn kv_to_host(c: &KvCache, len: usize) -> LayerKv {
    let nb = len / 4 + 1;
    let mut k = vec![0u8; NKV * len * HD * 2]; let mut v = vec![0u8; NKV * len * HD * 2];
    for h in 0..NKV {
        cp(k[h * len * HD * 2..].as_mut_ptr(), unsafe { metal_rt::contents_ptr(&c.k).add(h * c.cap * HD * 2) }, len * HD * 2);
        cp(v[h * len * HD * 2..].as_mut_ptr(), unsafe { metal_rt::contents_ptr(&c.v).add(h * c.cap * HD * 2) }, len * HD * 2);
    }
    LayerKv { k, v, raw: bytes_of(&c.idx.raw, len * 128 * 2), pooled: bytes_of(&c.idx.pooled, nb.min(c.cap / 4) * 128 * 2) }
}
fn kv_from_host(c: &mut KvCache, l: &LayerKv, len: usize, stored: usize) {
    for h in 0..NKV {
        cp(unsafe { metal_rt::contents_ptr(&c.k).add(h * c.cap * HD * 2) }, l.k[h * stored * HD * 2..].as_ptr(), len * HD * 2);
        cp(unsafe { metal_rt::contents_ptr(&c.v).add(h * c.cap * HD * 2) }, l.v[h * stored * HD * 2..].as_ptr(), len * HD * 2);
    }
    cp(metal_rt::contents_ptr(&c.idx.raw), l.raw.as_ptr(), len * 128 * 2);
    let np = ((len / 4 + 1) * 128 * 2).min(l.pooled.len());
    cp(metal_rt::contents_ptr(&c.idx.pooled), l.pooled.as_ptr(), np);
    c.len = len;
}
fn restore_state(seq: &mut SeqState, s: &StateSnap) {
    for (g, (rec, conv)) in seq.gdn.iter_mut().zip(&s.gdn) {
        cp(metal_rt::contents_ptr(&g.rec), rec.as_ptr(), rec.len());
        g.cur = 0; cp(metal_rt::contents_ptr(&g.conv[0]), conv.as_ptr(), conv.len());
    }
    seq.ple.cur = 0; cp(metal_rt::contents_ptr(&seq.ple.conv[0]), s.ple_conv.as_ptr(), s.ple_conv.len());
    seq.ple.ctx = s.ple_ctx; seq.pos = s.b;
}

/// Longest reusable boundary for `ids`. Returns (entry index, snapshot) with snap.b < ids.len().
pub fn lookup(ids: &[u32]) -> Option<(usize, Arc<StateSnap>, Vec<Arc<StateSnap>>)> {
    let mut g = CACHE.lock().unwrap();
    let pc = g.as_mut()?;
    let mut best: Option<(usize, Arc<StateSnap>)> = None;
    for (ei, e) in pc.entries.iter().enumerate() {
        let lcp = e.tokens.iter().zip(ids).take_while(|(a, b)| a == b).count();
        for s in &e.snaps {
            let b = s.b;
            if b >= ids.len() || b > lcp || b == 0 { continue; }
            // the MTP cache at position b-1 was computed with the token that followed it
            let nxt_ok = if b < e.tokens.len() { ids[b] == e.tokens[b] } else { ids[b] == e.next };
            if !nxt_ok { continue; }
            if best.as_ref().map_or(true, |(_, bs)| s.b > bs.b) { best = Some((ei, s.clone())); }
        }
    }
    best.map(|(ei, s)| {
        pc.tick += 1; let t = pc.tick; pc.entries[ei].used = t;
        let inh = pc.entries[ei].snaps.iter().filter(|x| x.b <= s.b).cloned().collect();
        (ei, s, inh)
    })
}

/// Restore main + MTP caches and recurrent state of entry `ei` at snapshot `s` into fresh sequence state.
pub fn restore(ei: usize, s: &StateSnap, seq: &mut SeqState, mtp_kv: &mut KvCache) {
    let g = CACHE.lock().unwrap();
    let e = &g.as_ref().unwrap().entries[ei];
    let stored = e.tokens.len();
    std::thread::scope(|sc| {
        let mut hs = vec![];
        for (c, l) in seq.kv.iter_mut().zip(&e.kv) { let w = S((c, l)); hs.push(sc.spawn(move || { let (c, l) = w.get(); kv_from_host(c, l, s.b, stored) })); }
        kv_from_host(mtp_kv, &e.kv[12], s.b, stored);
        for h in hs { h.join().unwrap(); }
    });
    restore_state(seq, s);
}

/// Store the finished prefill of `ids` (next = first generated token). `inherit` = snapshots to keep from the entry it extended.
pub fn insert(ids: &[u32], next: u32, seq: &SeqState, mtp_kv: &KvCache, mut snaps: Vec<Arc<StateSnap>>) {
    let mut g = CACHE.lock().unwrap();
    let Some(pc) = g.as_mut() else { return };
    let len = ids.len();
    let mut kv: Vec<LayerKv> = Vec::new();
    std::thread::scope(|sc| {
        let hs: Vec<_> = seq.kv.iter().map(|c| { let w = S(c); sc.spawn(move || S(kv_to_host(w.get(), len))) }).collect();
        for h in hs { kv.push(h.join().unwrap().get()); }
    });
    kv.push(kv_to_host(mtp_kv, len));
    // drop entries this one extends (their snapshots stay available through the shared Arcs)
    snaps.sort_by_key(|s| s.b); snaps.dedup_by_key(|s| s.b);
    pc.entries.retain(|e| !(e.tokens.len() <= len && ids[..e.tokens.len()] == e.tokens[..]));
    pc.tick += 1;
    pc.entries.push(Entry { tokens: ids.to_vec(), next, kv, snaps, used: pc.tick });
    // LRU eviction
    let size = |e: &Entry| e.kv.iter().map(|l| l.k.len() * 2 + l.raw.len() + l.pooled.len()).sum::<usize>() + e.snaps.iter().map(|s| s.bytes()).sum::<usize>();
    while pc.entries.len() > 1 && pc.entries.iter().map(size).sum::<usize>() > pc.budget {
        let i = pc.entries.iter().enumerate().min_by_key(|(_, e)| e.used).map(|(i, _)| i).unwrap();
        pc.entries.remove(i);
    }
}
