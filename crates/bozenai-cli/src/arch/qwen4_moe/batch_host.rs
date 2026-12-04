//! Host side of `--concurrency`: slot admission (prefill into a free slot), pipelined batched speculative rounds, per-slot
//! token readback and release. Driven by the server's engine thread through `engine::Engine::batch_*`.
use super::batch::{BatchScratch, Slot, MAX_B};
use super::model::{self, Model, Scratch};
use super::mtp::{Mtp, MtpState};
use super::ple::PleGpu;
use crate::Sampler;
use super::model::prefill_chunk;
use super::prefix;
use kernels::qwen4_moe::Kernels;
use kernels::{Pending, View};
use metal_rt::Device;
use std::collections::VecDeque;
use std::sync::Arc;

const EOS: [u32; 2] = [248046, 248044];
/// command buffers in flight, rounds per command buffer
const PDEPTH: usize = 3;
const GROUP: usize = 2;

/// One running sequence.
struct Run {
    slot: usize,
    ids: Vec<u32>,
    bonus: u32,
    snaps: Vec<Arc<prefix::StateSnap>>,
    n_out: usize,
    max_tokens: usize,
    /// rounds encoded / consumed for this sequence (ring index)
    enq: usize,
    done_rounds: usize,
    stopped: bool,
    /// verified tokens produced by rounds that are still in flight count toward this bound
    in_flight: usize,
}

/// An admission being prefilled slice by slice (`admit_begin` / `admit_advance`).
struct Admit {
    si: usize,
    ids: Vec<u32>,
    key: Vec<u32>,
    max_tokens: usize,
    sampling: Option<(f32, f32, u32, u32)>,
    is_vis: bool,
    draft_buf: metal_rt::Buffer,
    mids: metal_rt::Buffer,
    use_pc: bool,
    snaps: Vec<Arc<prefix::StateSnap>>,
    /// end of each prefill segment (snapshot / cache boundaries) and the index of the current one
    bounds: Vec<usize>,
    bi: usize,
    pos: usize,
    bonus: u32,
    last_rows: usize,
    drafts: Vec<u32>,
}

pub struct BatchState {
    pub kb: Kernels,
    bs: BatchScratch,
    slots: Vec<Slot>,
    free: Vec<usize>,
    runs: Vec<Run>,
    pend: VecDeque<(Pending, Vec<usize>, usize, usize)>,   // (cb, slot ids, rounds, depth)
    gpu: PleGpu,
    ema: f64,
    depth: usize,
    pub cap: usize,
    eos: [u32; 2],
    admit: Option<Admit>,
}

pub use crate::engine::SlotOut;

fn v(b: &metal_rt::Buffer) -> View<'_> { View::new(b) }

impl BatchState {
    pub fn new(dev: &Device, m: &Model, mtp: &Mtp, n: usize, cap: usize) -> Result<Self, String> {
        assert!((1..=MAX_B).contains(&n));
        let mut kb = Kernels::new_batch(dev.clone());
        let _ = &mut kb;
        let dn = mtp.draft.as_ref().map(|d| d.n).unwrap_or(0);
        let slots = (0..n).map(|_| Slot::new(dev, cap)).collect::<Result<Vec<_>, _>>()?;
        let eos = if std::env::var("BOZEN_IGNORE_EOS").is_ok() { [u32::MAX, u32::MAX - 1] } else { EOS };
        Ok(Self { kb, bs: BatchScratch::new(dev, dn)?, slots, free: (0..n).rev().collect(), runs: vec![], pend: VecDeque::new(), gpu: m.table.gpu(dev)?,
                  ema: 0.5, depth: 2, cap, eos, admit: None })
    }
    pub fn slots(&self) -> usize { self.slots.len() }
    pub fn active(&self) -> usize { self.runs.len() }
    pub fn has_free(&self) -> bool { !self.free.is_empty() }

    /// Wait for every in-flight round and return the tokens they produced (needed before the slot set changes).
    pub fn drain(&mut self) -> Result<Vec<SlotOut>, String> {
        let mut out = vec![];
        while !self.pend.is_empty() { out.extend(self.complete_one()?); }
        Ok(out)
    }

    /// Prefill `ids` into a free slot (main model + MTP head, prefix cache), then set up its speculative state. The pipeline is
    /// drained first; tokens produced while draining are returned too. Returns (slot, first token or None on immediate EOS, drained).
    #[allow(clippy::too_many_arguments)]
    pub fn admit(&mut self, m: &Model, mtp: &Mtp, sc: &Scratch, ms: &mut MtpState, ids: &[u32], max_tokens: usize, sampling: Option<(f32, f32, u32, u32)>)
        -> Result<(usize, Option<u32>, Vec<SlotOut>), String> {
        self.admit_vis(m, mtp, sc, ms, ids, max_tokens, sampling, None)
    }
    /// `admit` for an image prompt: `vis` = (the vision kernel set, image features at their pad rows, M-RoPE table,
    /// prefix-cache key with the pads as image pseudo-ids). Prefill and MTP priming run on the vision set exactly as a
    /// single-sequence image request; the slot keeps the M-RoPE table for its rounds on the batch set.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn admit_vis(&mut self, m: &Model, mtp: &Mtp, sc: &Scratch, ms: &mut MtpState, ids: &[u32], max_tokens: usize, sampling: Option<(f32, f32, u32, u32)>,
                     mut vis: Option<(&mut Kernels, std::rc::Rc<model::VisEmbed>, (metal_rt::Buffer, metal_rt::Buffer), Vec<u32>)>)
        -> Result<(usize, Option<u32>, Vec<SlotOut>), String> {
        let mut outs = self.admit_begin(m, sc, ms, ids, max_tokens, sampling, vis.take().map(|(_, e, r, k)| (e, r, k)))?;
        loop {
            let (vk, rows) = (vis.as_mut().map(|v| &mut *v.0), usize::MAX);
            let p = self.admit_advance(m, mtp, sc, ms, vk, rows)?;
            outs.extend(p.outs);
            if let Some((si, first)) = p.done { return Ok((si, first, outs)); }
        }
    }

    pub fn admitting(&self) -> bool { self.admit.is_some() }
    pub fn admit_is_vis(&self) -> bool { self.admit.as_ref().is_some_and(|a| a.is_vis) }

    /// Start an admission: drain the pipeline, reserve a slot, restore the longest cached prefix and plan the prefill segments.
    /// `admit_advance` then prefills them (a slice at a time) and finishes the slot. Returns the tokens produced while draining.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn admit_begin(&mut self, _m: &Model, sc: &Scratch, ms: &mut MtpState, ids: &[u32], max_tokens: usize, sampling: Option<(f32, f32, u32, u32)>,
                       vis: Option<(std::rc::Rc<model::VisEmbed>, (metal_rt::Buffer, metal_rt::Buffer), Vec<u32>)>)
        -> Result<Vec<SlotOut>, String> {
        if self.admit.is_some() { return Err("an admission is already in progress".into()); }
        let drained = self.drain()?;
        let si = self.free.pop().ok_or("no free slot")?;
        let depth_max = 3usize;
        if ids.len() + max_tokens + (depth_max + 1) * GROUP * (PDEPTH + 2) + 8 >= self.cap { self.free.push(si); return Err(format!("prompt of {} tokens plus max_tokens exceeds the per-slot context of {}", ids.len(), self.cap)); }
        let (rope, emb, key) = match vis { Some((emb, rope, key)) => (Some(rope), Some(emb), key), None => (None, None, ids.to_vec()) };
        let is_vis = rope.is_some();
        let dev = self.kb.dev.clone();
        let slot = &mut self.slots[si];
        slot.seq.reset();
        slot.seq.vis = emb;   // image features replace the pad embeddings of the prompt chunks
        slot.rope = rope;
        slot.mkv.len = 0;
        std::mem::swap(&mut ms.kv, &mut slot.mkv);   // the shared MTP work state runs on this slot's MTP cache
        let res = (|| -> Result<Admit, String> {
            let seq = &mut slot.seq;
            let draft_buf = dev.alloc(16)?;
            let mids = dev.alloc(sc.max_t.max(2048) * 4 + 64)?;
            let chunk = sc.max_t.min(prefill_chunk());
            let use_pc = prefix::enabled();
            let (mut start, mut snaps): (usize, Vec<Arc<prefix::StateSnap>>) = (0, vec![]);
            if use_pc { if let Some((ei, s, inh)) = prefix::lookup(&key) { prefix::restore(ei, &s, seq, &mut ms.kv); start = s.b; snaps = inh; } }
            crate::engine::LAST_CACHED.store(start, std::sync::atomic::Ordering::Relaxed);
            let rem = ids.len() - start;
            let nseg = rem.div_ceil(chunk).max(1);
            let chunk = rem.div_ceil(nseg).div_ceil(64).saturating_mul(64).min(chunk).max(64);
            // image prompts: a segment (and cache) boundary right after the last image pad, as the single-sequence path
            let img_end = seq.vis.as_ref().and_then(|v| v.abs.last()).map(|&l| l + 1).filter(|&b| use_pc && b > start && b < ids.len());
            let mut bounds: Vec<usize> = Vec::new();
            { let mut pos = start; while pos < ids.len() {
                let mut end = (pos + chunk).min(ids.len());
                if let Some(b) = img_end { if b > pos && b < end { end = b; } }
                bounds.push(end); pos = end; } }
            Ok(Admit { si, ids: ids.to_vec(), key: key.clone(), max_tokens, sampling, is_vis, draft_buf, mids, use_pc, snaps, bounds, bi: 0, pos: start,
                       bonus: 0, last_rows: 1, drafts: vec![] })
        })();
        std::mem::swap(&mut ms.kv, &mut slot.mkv);
        match res {
            Ok(t) => { self.admit = Some(t); Ok(drained) }
            Err(e) => { slot.seq.vis = None; self.free.push(si); Err(e) }
        }
    }

    /// Prefill up to `max_rows` more prompt rows of the admission in progress (a whole segment at a time when `max_rows` is
    /// `usize::MAX`: the original single-call behaviour), draining the pipeline first. When the prompt is complete the slot is
    /// finished and joins the running set.
    #[allow(clippy::too_many_arguments)]
    pub fn admit_advance(&mut self, m: &Model, mtp: &Mtp, sc: &Scratch, ms: &mut MtpState, vis_k: Option<&mut Kernels>, max_rows: usize)
        -> Result<crate::engine::AdmitProgress, String> {
        let mut outs = self.drain()?;
        let mut t = self.admit.take().ok_or("no admission in progress")?;
        let si = t.si;
        let is_vis = t.is_vis;
        let k: &mut Kernels = match vis_k { Some(kv) => { kv.set_rope(self.slots[si].rope.clone()); kv } None => &mut self.kb };
        let slot = &mut self.slots[si];
        std::mem::swap(&mut ms.kv, &mut slot.mkv);
        let res = (|| -> Result<bool, String> {
            let seq = &mut slot.seq;
            let len = t.ids.len();
            let slice = if max_rows == usize::MAX { usize::MAX } else { (max_rows / 64 * 64).max(64) };
            while t.pos < len {
                let seg_end = t.bounds[t.bi];
                let end = if slice == usize::MAX { seg_end } else { (t.pos + slice).min(seg_end) };
                let c = &t.ids[t.pos..end];
                let last = end == len;
                if last { t.last_rows = c.len(); }
                t.bonus = m.forward_opt(k, c, sc, seq, None, last)?;
                if last { if let Some((temp, top_p, top_k, seed)) = t.sampling {
                    let mut smp = Sampler { temp, top_k: top_k as usize, top_p, rng: (seed as u64) << 1 | 1 };
                    t.bonus = smp.sample(metal_rt::read_bytes(&sc.logits, model::VOCAB * 2));
                } }
                let mut shifted: Vec<u32> = t.ids[t.pos + 1..end].to_vec();
                shifted.push(if last { t.bonus } else { t.ids[end] });
                unsafe { std::ptr::copy_nonoverlapping(shifted.as_ptr(), metal_rt::contents_ptr(&t.mids) as *mut u32, shifted.len()) };
                let p = k.begin()?;
                mtp.forward(m, k, &p, c.len(), v(&t.mids), v(&sc.hidden), ms, if last { Some(v(&t.draft_buf)) } else { None })?;
                p.finish()?;
                if end == seg_end {
                    if t.use_pc { t.snaps.push(Arc::new(prefix::snap_state(seq, end))); }
                    t.bi += 1;
                }
                t.pos = end;
                if slice != usize::MAX && t.pos < len { return Ok(false); }   // yield: the server decodes the other sequences now
            }
            // initial chained drafts d1..d3 (greedy, one-hot q)
            let mut drafts = vec![unsafe { *(metal_rt::contents_ptr(&t.draft_buf) as *const u32) }];
            for j in 1..3usize {
                unsafe { *(metal_rt::contents_ptr(&t.mids) as *mut u32) = drafts[j - 1]; }
                let hb = ms.sc.hidden.clone();
                let hin = View { buf: &hb, offset: if j == 1 { (t.last_rows - 1) * 4 * 2048 * 2 } else { 0 } };
                let p = k.begin()?;
                mtp.forward(m, k, &p, 1, v(&t.mids), hin, ms, Some(v(&t.draft_buf)))?;
                p.finish()?;
                drafts.push(unsafe { *(metal_rt::contents_ptr(&t.draft_buf) as *const u32) });
            }
            slot.sp.init_n(len, t.bonus, &drafts, seq.ple.ctx);
            t.drafts = drafts;
            Ok(true)
        })();
        std::mem::swap(&mut ms.kv, &mut slot.mkv);
        if is_vis { k.set_rope(None); }
        let finished = match res {
            Ok(f) => f,
            Err(e) => { slot.seq.vis = None; self.free.push(si); return Err(e); }
        };
        if !finished { self.admit = Some(t); return Ok(crate::engine::AdmitProgress { outs, done: None }); }
        slot.seq.vis = None;
        let Admit { key, max_tokens, sampling, snaps, bonus, drafts, .. } = t;
        // per-sequence sampling setup (as in spec_generate)
        let dtemp: f32 = std::env::var("BOZEN_DRAFT_TEMP").ok().and_then(|v| v.parse().ok()).unwrap_or(sampling.map(|x| x.0).unwrap_or(1.0));
        let qdraft = sampling.is_some() && mtp.draft.is_some() && dtemp > 0.0 && std::env::var("BOZEN_GREEDY_DRAFTS").is_err();
        slot.sample = sampling;
        slot.qdraft = qdraft;
        slot.dsample = if qdraft { sampling.map(|(_, tp, tk, seed)| (dtemp, tp, tk, seed ^ 0x5bd1e995)) } else { None };
        if qdraft { slot.sp.init_q_onehot(&drafts); }
        if self.eos.contains(&bonus) || max_tokens == 0 {
            self.release(si, &key, bonus, snaps);
            return Ok(crate::engine::AdmitProgress { outs, done: Some((si, None)) });
        }
        self.runs.push(Run { slot: si, ids: key, bonus, snaps, n_out: 1, max_tokens, enq: 0, done_rounds: 0, stopped: max_tokens <= 1, in_flight: 0 });
        if max_tokens <= 1 { outs.extend(self.retire()?); }
        Ok(crate::engine::AdmitProgress { outs, done: Some((si, Some(bonus))) })
    }

    fn release(&mut self, si: usize, ids: &[u32], next: u32, snaps: Vec<Arc<prefix::StateSnap>>) {
        if prefix::enabled() { let sl = &self.slots[si]; prefix::insert(ids, next, &sl.seq, &sl.mkv, snaps); }
        for g in &mut self.slots[si].seq.gdn { g.defer = false; }
        self.free.push(si);
    }

    /// Drop finished sequences (after their in-flight rounds completed) and free their slots.
    fn retire(&mut self) -> Result<Vec<SlotOut>, String> {
        if !self.runs.iter().any(|r| r.stopped) { return Ok(vec![]); }
        let mut out = self.drain()?;
        let mut keep = vec![];
        for r in std::mem::take(&mut self.runs) {
            if r.stopped { out.push(SlotOut { slot: r.slot, toks: vec![], done: true }); self.release(r.slot, &r.ids, r.bonus, r.snaps); } else { keep.push(r); }
        }
        self.runs = keep;
        Ok(out)
    }

    /// Keep the pipeline full and consume the oldest command buffer. Returns the tokens it verified per slot.
    pub fn step(&mut self, m: &Model, mtp: &Mtp) -> Result<Vec<SlotOut>, String> {
        if self.runs.is_empty() { return self.drain(); }
        let adapt = std::env::var("BOZEN_SPEC_DEPTH").is_err();
        while self.pend.len() < PDEPTH && self.runs.iter().any(|r| !r.stopped) {
            if adapt { if self.depth == 2 && self.ema >= 0.72 { self.depth = 3; } else if self.depth == 3 && self.ema < 0.55 { self.depth = 2; } }
            else { self.depth = std::env::var("BOZEN_SPEC_DEPTH").ok().and_then(|v| v.parse().ok()).unwrap_or(2).clamp(1, 3); }
            let depth = self.depth; let rows = depth + 1;
            let members: Vec<usize> = self.runs.iter().filter(|r| !r.stopped).map(|r| r.slot).collect();
            for r in self.runs.iter_mut().filter(|r| !r.stopped) {
                let pos_upper = r.ids.len() + r.n_out - 1 + rows * r.in_flight + rows;
                self.slots[r.slot].nb_max = pos_upper / 4 + 2;
            }
            let p = self.kb.begin()?;
            for g in 0..GROUP {
                // per-round grid bound grows by one round of rows
                let mut refs: Vec<&mut Slot> = Vec::new();
                for (i, s) in self.slots.iter_mut().enumerate() { if members.contains(&i) { if g > 0 { s.nb_max += rows; } refs.push(s); } }
                m.batch_round(&mut self.kb, &p, &self.bs, mtp, &self.gpu, &mut refs, depth)?;
            }
            self.pend.push_back((p.commit(), members.clone(), GROUP, depth));
            for r in self.runs.iter_mut().filter(|r| members.contains(&r.slot)) { r.enq += GROUP; r.in_flight += GROUP; }
        }
        let mut out = self.complete_one()?;
        out.extend(self.retire()?);
        Ok(out)
    }

    fn complete_one(&mut self) -> Result<Vec<SlotOut>, String> {
        let Some((pd, members, cnt, depth)) = self.pend.pop_front() else { return Ok(vec![]) };
        let gpu = pd.wait()?;
        if std::env::var("BOZEN_TIMING").is_ok() {
            let toks: usize = members.iter().map(|&s| (0..cnt).map(|i| { let r = self.runs.iter().find(|r| r.slot == s).map(|r| r.done_rounds).unwrap_or(0); self.slots[s].sp.entry_n(r + i, depth + 1).0 + 1 }).sum::<usize>()).sum();
            eprintln!("[batch B={} depth {depth}: {:.2} ms GPU/round, {:.2} tok/round/seq, {:.0} tok/s aggregate]", members.len(), gpu * 1e3 / cnt as f64, toks as f64 / (cnt * members.len()) as f64, toks as f64 / gpu);
        }
        let mut out = vec![];
        for r in self.runs.iter_mut().filter(|r| members.contains(&r.slot)) {
            let mut toks = vec![];
            for _ in 0..cnt {
                let (a, ts) = self.slots[r.slot].sp.entry_n(r.done_rounds, depth + 1);
                r.done_rounds += 1; r.in_flight -= 1;
                self.ema += (if a >= 2 { 1.0 } else { 0.0 } - self.ema) / 12.0;
                for t in ts {
                    if r.stopped { break; }
                    if self.eos.contains(&t) { r.stopped = true; break; }
                    toks.push(t); r.n_out += 1;
                    if r.n_out >= r.max_tokens { r.stopped = true; }
                }
            }
            if !toks.is_empty() { out.push(SlotOut { slot: r.slot, toks, done: false }); }
        }
        Ok(out)
    }
}

/// Shared prefill work state for admissions (one MTP scratch; slots bring their own MTP KV cache).
pub fn prefill_mtp_state(dev: &Device, cap: usize, max_t: usize) -> Result<MtpState, String> { MtpState::new(dev, cap, max_t) }
