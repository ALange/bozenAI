//! Inkling 2 prompt-prefix cache: the state after the first `b` prompt positions (every visit's KV rows - the last
//! 1024 for sliding-window visits -, every visit's four conv windows, and the DSpark context ring) is kept in host
//! memory; a later prompt that starts with the same `b` key tokens restores it and prefills only the rest. Image
//! placeholders are keyed by image content (pseudo ids), so different images never match. LRU within a byte budget.
use super::{is_sliding, schedule, State, CONV_LEN};
use metal_rt::Buffer;

const SLIDE: usize = super::SLIDING;
const ROW: usize = 1024 * 2;   // bytes of one K (or V) row of a visit

struct Entry { key: Vec<u32>, b: usize, kv: Vec<(usize, Vec<u8>, Vec<u8>)>, conv: Vec<u8>, ring: Option<(Vec<Vec<u8>>, Vec<u8>)>, used: u64 }
impl Entry { fn bytes(&self) -> usize { self.kv.iter().map(|x| x.1.len() * 2).sum::<usize>() + self.conv.len() + self.ring.as_ref().map_or(0, |r| r.0.iter().map(|x| x.len()).sum::<usize>()) } }

#[derive(Default)]
pub struct PrefixCache { entries: Vec<Entry>, tick: u64, budget: usize, pub enabled: bool }

struct P(usize); unsafe impl Send for P {}

/// Rows [r0, r0 + n) of a visit cache as contiguous (physical row, row offset within the range, rows) pieces: one for a
/// linear cache, up to two for a ring (`kmask` = ring rows - 1).
fn pieces(r0: usize, n: usize, kmask: u32) -> Vec<(usize, usize, usize)> {
    if kmask == u32::MAX || n == 0 { return vec![(r0, 0, n)]; }
    let ring = kmask as usize + 1;
    let p0 = r0 & kmask as usize;
    let first = n.min(ring - p0);
    let mut v = vec![(p0, 0, first)];
    if first < n { v.push((0, first, n - first)); }
    v
}
fn par_copy(jobs: Vec<(usize, usize, usize)>) {   // (src, dst, len)
    std::thread::scope(|s| {
        let per = jobs.len().div_ceil(8).max(1);
        for ch in jobs.chunks(per) {
            let ch: Vec<(P, P, usize)> = ch.iter().map(|&(a, b, n)| (P(a), P(b), n)).collect();
            s.spawn(move || for (a, b, n) in ch { unsafe { std::ptr::copy_nonoverlapping(a.0 as *const u8, b.0 as *mut u8, n) } });
        }
    });
}

impl PrefixCache {
    pub fn enable(&mut self) {
        let gb: f64 = std::env::var("BOZEN_INK_PREFIX_GB").ok().and_then(|v| v.parse().ok()).unwrap_or(8.0);
        self.budget = (gb * 1e9) as usize;
        self.enabled = gb > 0.0;
        if self.enabled { crate::prefix::publish(self.entries.len(), 0, self.budget); }
    }

    /// Longest cached boundary b < key.len() whose key is a prefix of `key`.
    pub fn lookup(&mut self, key: &[u32]) -> Option<usize> {
        if !self.enabled { return None; }
        let best = self.entries.iter().enumerate().filter(|(_, e)| e.b < key.len() && key[..e.b] == e.key[..]).max_by_key(|(_, e)| e.b).map(|(i, _)| i)?;
        self.tick += 1;
        self.entries[best].used = self.tick;
        Some(best)
    }
    pub fn has(&self, key: &[u32]) -> bool { self.entries.iter().any(|e| e.key == key) }
    pub fn boundary(&self, i: usize) -> usize { self.entries[i].b }

    /// Restore entry `i` into `st` (KV lengths = b) and, when present, the draft ring (returns it for the caller).
    pub fn restore(&self, i: usize, st: &mut State, ring: Option<(&[Buffer], &Buffer)>) {
        let e = &self.entries[i];
        let mut jobs = Vec::new();
        for (vs, (r0, k, v)) in st.visits.iter_mut().zip(&e.kv) {
            for (phys, off, rows) in pieces(*r0, k.len() / ROW, vs.kmask) {
                jobs.push((k.as_ptr() as usize + off * ROW, metal_rt::contents_ptr(&vs.kc) as usize + phys * ROW, rows * ROW));
                jobs.push((v.as_ptr() as usize + off * ROW, metal_rt::contents_ptr(&vs.vc) as usize + phys * ROW, rows * ROW));
            }
            vs.len = e.b;
        }
        for (j, vs) in st.visits.iter().enumerate() { jobs.push((e.conv.as_ptr() as usize + j * CONV_LEN, metal_rt::contents_ptr(&vs.conv) as usize, CONV_LEN)); }
        if let (Some((bufs, rowsf)), Some((saved, srow))) = (ring, &e.ring) {
            for (b, s) in bufs.iter().zip(saved) { jobs.push((s.as_ptr() as usize, metal_rt::contents_ptr(b) as usize, s.len())); }
            jobs.push((srow.as_ptr() as usize, metal_rt::contents_ptr(rowsf) as usize, srow.len()));
        }
        par_copy(jobs);
    }

    /// Store the state right after `key.len()` positions (KV lengths must equal it).
    pub fn insert(&mut self, key: &[u32], st: &State, ring: Option<(&[Buffer], &Buffer)>) {
        if !self.enabled || self.has(key) { return; }
        let b = key.len();
        let sched = schedule();
        let mut kv = Vec::with_capacity(st.visits.len());
        let mut jobs = Vec::new();
        for (vs, &layer) in st.visits.iter().zip(&sched) {
            let r0 = if is_sliding(layer) { b.saturating_sub(SLIDE) } else { 0 };
            kv.push((r0, vec![0u8; (b - r0) * ROW], vec![0u8; (b - r0) * ROW]));
            let _ = vs;
        }
        let mut conv = vec![0u8; st.visits.len() * CONV_LEN];
        for (vs, (r0, k, v)) in st.visits.iter().zip(kv.iter_mut()) {
            for (phys, off, rows) in pieces(*r0, k.len() / ROW, vs.kmask) {
                jobs.push((metal_rt::contents_ptr(&vs.kc) as usize + phys * ROW, k.as_mut_ptr() as usize + off * ROW, rows * ROW));
                jobs.push((metal_rt::contents_ptr(&vs.vc) as usize + phys * ROW, v.as_mut_ptr() as usize + off * ROW, rows * ROW));
            }
        }
        for (j, vs) in st.visits.iter().enumerate() { jobs.push((metal_rt::contents_ptr(&vs.conv) as usize, conv.as_mut_ptr() as usize + j * CONV_LEN, CONV_LEN)); }
        let ring = ring.map(|(bufs, rowsf)| {
            let mut saved: Vec<Vec<u8>> = bufs.iter().map(|b| vec![0u8; metal_rt::buffer_len(b)]).collect();
            let mut srow = vec![0u8; metal_rt::buffer_len(rowsf)];
            for (b, s) in bufs.iter().zip(saved.iter_mut()) { jobs.push((metal_rt::contents_ptr(b) as usize, s.as_mut_ptr() as usize, s.len())); }
            jobs.push((metal_rt::contents_ptr(rowsf) as usize, srow.as_mut_ptr() as usize, srow.len()));
            (saved, srow)
        });
        par_copy(jobs);
        self.tick += 1;
        // a stored prefix of the new key is superseded
        self.entries.retain(|e| !(e.b <= b && key[..e.b] == e.key[..]));
        self.entries.push(Entry { key: key.to_vec(), b, kv, conv, ring, used: self.tick });
        while self.entries.len() > 1 && self.entries.iter().map(|e| e.bytes()).sum::<usize>() > self.budget {
            let i = self.entries.iter().enumerate().min_by_key(|(_, e)| e.used).map(|(i, _)| i).unwrap();
            self.entries.remove(i);
        }
        crate::prefix::publish(self.entries.len(), self.entries.iter().map(|e| e.bytes()).sum(), self.budget);
    }
}
