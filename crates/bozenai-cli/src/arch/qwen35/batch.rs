//! Qwen3.8-27B multi-sequence speculative decoding (`serve --concurrency N`) on the `qwen35_b` kernel set.
//! One command buffer per round: each sequence's pending rollback + MTP commit + chained drafts (as in the single-user fused
//! loop), then ONE verify pass over the rows of all sequences (sequence s owns rows row0[s]..row0[s]+r[s]): norms, projections,
//! MLP and lm_head read their weights once for all rows; GDN conv/recurrence and attention run per sequence on its own state.
//! The host then applies the exact (greedy or rejection-sampling) acceptance test per sequence.
use super::attn::KvCache;
use super::model::{Mixer, Model, Scratch, SeqState, VERIFY_ROWS};
use super::mtp::{Mtp, MtpState, MTP_PREFILL};
use super::spec::{prime_mtp, seed_rows};
use super::*;
use crate::engine::SlotOut;
use crate::Sampler;
use kernels::{Pass, View};

pub const MAX_B: usize = 8;
pub const MAX_T: usize = MAX_B * VERIFY_ROWS;
/// bytes of attention partials per sequence (<= 65 chunks x NKV x 5 rows x 6 heads x (HD + 2) fp32)
const PART_SEQ: usize = NKV * 66 * VERIFY_ROWS * (NQ / NKV) * (HD + 2) * 4;

fn v(b: &Buffer) -> View<'_> { View::new(b) }
/// Dev ablation: `Q35B_SKIP=mtp,gdn,attn,mlp,lm,proj` drops stages (garbage output, timing only).
fn skip(stage: &str) -> bool {
    static S: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    S.get_or_init(|| std::env::var("Q35B_SKIP").unwrap_or_default()).split(',').any(|x| x == stage)
}
fn at(b: &Buffer, off: usize) -> View<'_> { View { buf: b, offset: off } }

/// What the next round must do first for a sequence: (accepted a, depth of that round, commit tokens, MTP kv length before
/// that round's drafts, first verify row of that round in the batch scratch).
type PendingCommit = (usize, usize, Vec<u32>, usize, usize);

pub struct QSlot {
    pub st: SeqState,
    pub ms: MtpState,
    ids: Buffer, vci: Buffer, vcv: Buffer, mci: Buffer, mcv: Buffer, qid: Buffer, qp: Buffer,
    sampler: Option<Sampler>,
    dsamp: Option<(usize, f32, f32, u32)>,
    cur: u32,
    pending: Option<PendingCommit>,
    round_no: usize,
    depth: usize,
    acc_ema: [f64; 5],
    n_gen: usize,
    max_tokens: usize,
    /// M-RoPE table of an image prompt (t/h/w positions, [len, delta]); None = text (the batch set's null table)
    rope: Option<(Buffer, Buffer)>,
    /// prompt-prefix cache entry to store when the sequence ends: (key, first token, MTP cache copy, state snapshots)
    pc: Option<(Vec<u32>, u32, super::prefix::MtpKv, Vec<std::sync::Arc<super::prefix::StateSnap>>)>,
}

/// An admission being prefilled slice by slice (`admit_begin` / `admit_advance`).
struct Admit {
    si: usize,
    ids: Vec<u32>,
    key: Vec<u32>,
    max_tokens: usize,
    sampler: Option<Sampler>,
    is_vis: bool,
    next: Buffer,
    use_pc: bool,
    snaps: Vec<std::sync::Arc<super::prefix::StateSnap>>,
    /// end of each prefill segment (snapshot / cache boundaries) and the index of the current one
    bounds: Vec<usize>,
    bi: usize,
    pos: usize,
    cur: u32,
    /// first row of the last forward pass (its normed rows feed the MTP seed row)
    last_start: usize,
}

pub struct Q35Batch {
    pub kb: Kernels,
    sc: Scratch,
    logits: Buffer,
    part: Buffer,
    slots: Vec<QSlot>,
    active: Vec<usize>,
    free: Vec<usize>,
    pub cap: usize,
    /// measured round cost (ms) by total verify rows (EMA; prior from a 27B sweep: flat-ish <= 8 rows on the packed
    /// int4 kernels, a step to the tile GEMM above 8 rows)
    cost: Vec<f64>,
    depth: usize,
    admit: Option<Admit>,
}

impl QSlot {
    fn new(dev: &Device, cap: usize) -> Result<Self, String> {
        let a = |n: usize| dev.alloc(n);
        Ok(Self { st: SeqState::new(dev, cap)?, ms: MtpState::new(dev, cap + 8, MTP_PREFILL)?, ids: a(64)?, vci: a(VERIFY_ROWS * 256)?, vcv: a(VERIFY_ROWS * 256)?,
                  mci: a(256)?, mcv: a(256)?, qid: a(VERIFY_ROWS * 256)?, qp: a(VERIFY_ROWS * 256)?, sampler: None, dsamp: None, cur: 0,
                  pending: None, round_no: 0, depth: 3, acc_ema: [0.84, 0.78, 0.80, 0.80, 0.80], n_gen: 0, max_tokens: 0, rope: None, pc: None })
    }
    fn set_id(&self, slot: usize, tok: u32) { unsafe { *(metal_rt::contents_ptr(&self.ids) as *mut u32).add(slot) = tok } }
}

fn u32s(b: &Buffer, off: usize, n: usize) -> Vec<u32> { unsafe { std::slice::from_raw_parts((metal_rt::contents_ptr(b) as *const u32).add(off), n).to_vec() } }
fn f32s(b: &Buffer, off: usize, n: usize) -> Vec<f32> { unsafe { std::slice::from_raw_parts((metal_rt::contents_ptr(b) as *const f32).add(off), n).to_vec() } }

/// MTP draft head after a pass of the slot's MTP state: lm_head (or the reduced draft head) -> next draft into ids[slot + 1].
fn head(m: &Model, mtp: &Mtp, k: &mut Kernels, p: &Pass, s: &QSlot, slot: usize, ctr: u32) -> Result<(), String> {
    let dv = mtp.draft.as_ref().filter(|_| std::env::var("Q35_FULL_DRAFT_HEAD").is_err());
    let (lw, nv) = match dv { Some(d) => (d.qw(), d.n), None => (m.lm_head, VOCAB) };
    let map = dv.map(|d| View::new(&d.map));
    k.qmv(p, &lw, 1, v(&s.ms.sc.out), v(s.ms.sc.logits()))?;
    let out = at(&s.ids, (slot + 1) * 4);
    match s.dsamp {
        Some((kk, temp, top_p, seed)) => {
            k.logits_topk(p, 1, nv, kk, v(s.ms.sc.logits()), v(&s.mci), v(&s.mcv))?;
            k.draft_pick(p, kk, temp, top_p, seed, ctr, v(&s.mci), v(&s.mcv), out, at(&s.qid, slot * 256), at(&s.qp, slot * 256), map)
        }
        None => match map {
            Some(mp) => { k.logits_topk(p, 1, nv, 1, v(s.ms.sc.logits()), v(&s.mci), v(&s.mcv))?; k.cand_map(p, v(&s.mci), mp, out) }
            None => k.argmax_bf16(p, VOCAB, v(s.ms.sc.logits()), out),
        },
    }
}

impl Q35Batch {
    pub fn new(dev: &Device, n: usize, cap: usize) -> Result<Self, String> {
        assert!((1..=MAX_B).contains(&n));
        let slots = (0..n).map(|_| QSlot::new(dev, cap)).collect::<Result<Vec<_>, _>>()?;
        Ok(Self { kb: Kernels::new_batch(dev.clone()), sc: Scratch::new(dev, MAX_T)?, logits: dev.alloc(MAX_T * VOCAB * 2)?, part: dev.alloc(MAX_B * PART_SEQ)?,
                  slots, active: vec![], free: (0..n).rev().collect(), cap,
                  cost: (0..=MAX_T).map(|t| if t <= 8 { 21.0 + 1.1 * t as f64 } else { 48.0 + 0.8 * t as f64 }).collect(), depth: 2, admit: None })
    }
    pub fn slots(&self) -> usize { self.slots.len() }
    pub fn has_free(&self) -> bool { !self.free.is_empty() }
    pub fn active(&self) -> usize { self.active.len() }

    /// Prefill `ids` into a free slot (backbone + MTP priming on the batch kernels), seed the first draft.
    /// Returns (slot, first token, nothing drained — rounds are synchronous).
    #[allow(clippy::too_many_arguments)]
    pub fn admit(&mut self, m: &Model, mtp: &Mtp, psc: &Scratch, ids: &[u32], max_tokens: usize, sampling: Option<(f32, f32, u32, u32)>)
        -> Result<(usize, Option<u32>, Vec<SlotOut>), String> {
        self.admit_vis(m, mtp, psc, ids, max_tokens, sampling, None)
    }
    /// `admit` for an image prompt: `vis` = (the vision kernel set, image features at their pad rows, M-RoPE table).
    /// The prompt is prefilled (and the MTP head primed) on the vision set exactly as a single-sequence image request;
    /// the slot keeps the M-RoPE table for its decode rounds on the batch set.
    #[allow(clippy::too_many_arguments)]
    pub fn admit_vis(&mut self, m: &Model, mtp: &Mtp, psc: &Scratch, ids: &[u32], max_tokens: usize, sampling: Option<(f32, f32, u32, u32)>,
                     mut vis: Option<(&mut Kernels, std::rc::Rc<super::model::VisEmbed>, (Buffer, Buffer), Vec<u32>)>)
        -> Result<(usize, Option<u32>, Vec<SlotOut>), String> {
        self.admit_begin(psc, ids, max_tokens, sampling, vis.take().map(|(_, e, r, k)| (e, r, k)))?;
        loop {
            let vk = vis.as_mut().map(|v| &mut *v.0);
            let p = self.admit_advance(m, mtp, psc, vk, usize::MAX)?;
            if let Some((si, first)) = p.done { return Ok((si, first, p.outs)); }
        }
    }

    pub fn admitting(&self) -> bool { self.admit.is_some() }
    pub fn admit_is_vis(&self) -> bool { self.admit.as_ref().is_some_and(|a| a.is_vis) }

    /// Start an admission: reserve a slot, restore the longest cached prefix, plan the prefill segments.
    /// `admit_advance` then prefills them (a slice at a time) and finishes the slot.
    #[allow(clippy::type_complexity)]
    pub fn admit_begin(&mut self, psc: &Scratch, ids: &[u32], max_tokens: usize, sampling: Option<(f32, f32, u32, u32)>,
                       vis: Option<(std::rc::Rc<super::model::VisEmbed>, (Buffer, Buffer), Vec<u32>)>) -> Result<(), String> {
        if self.admit.is_some() { return Err("an admission is already in progress".into()); }
        if ids.is_empty() { return Err("empty prompt".into()); }
        if ids.len() + max_tokens + VERIFY_ROWS + 8 > self.cap { return Err(format!("prompt of {} tokens plus max_tokens exceeds the per-slot context of {}", ids.len(), self.cap)); }
        let si = self.free.pop().ok_or("no free slot")?;
        let (rope, emb, key): (Option<(Buffer, Buffer)>, _, Vec<u32>) = match vis {
            Some((emb, rope, key)) => (Some(rope), Some(emb), key),
            None => (None, None, ids.to_vec()),
        };
        let is_vis = rope.is_some();
        let s = &mut self.slots[si];
        s.rope = rope;
        s.st.reset(); s.ms.reset(); s.pending = None; s.round_no = 0; s.depth = self.depth; s.acc_ema = [0.84, 0.78, 0.80, 0.80, 0.80];
        s.st.vis = emb;   // image features replace the pad embeddings of the prompt chunks
        let sampler = sampling.map(|(temp, top_p, top_k, seed)| Sampler { temp, top_k: top_k as usize, top_p, rng: (seed as u64) | 1 });
        s.pc = None;
        let res = (|| -> Result<Admit, String> {
            let chunk = psc.max_t;
            let dev = self.kb.dev.clone();
            let next = dev.alloc(ids.len().max(1) * 4)?;
            unsafe { std::ptr::copy_nonoverlapping(ids[1..].as_ptr(), metal_rt::contents_ptr(&next) as *mut u32, ids.len() - 1) };
            // prompt-prefix cache (as the single-sequence path): restore the longest cached prefix, prefill the rest
            let use_pc = super::prefix::enabled() && ids.len() > 1;
            let (mut start, mut snaps): (usize, Vec<std::sync::Arc<super::prefix::StateSnap>>) = (0, vec![]);
            if use_pc {
                if let Some((ei, sn, inh)) = super::prefix::lookup(&key) {
                    super::prefix::restore(ei, &sn, &mut s.st, Some(&mut s.ms.kv));
                    start = sn.b; snaps = inh;
                    crate::engine::LAST_CACHED.store(start, std::sync::atomic::Ordering::Relaxed);
                }
            }
            // segments from `start`; image prompts: an extra boundary right after the last image pad (a cacheable prefix)
            let img_end = s.st.vis.as_ref().and_then(|v| v.abs.last()).map(|&l| l + 1).filter(|&b| use_pc && b > start && b < ids.len());
            let mut bounds: Vec<usize> = Vec::new();
            { let mut pos = start; while pos < ids.len() { let mut end = (pos + chunk).min(ids.len()); if let Some(b) = img_end { if b > pos && b < end { end = b; } } bounds.push(end); pos = end; } }
            Ok(Admit { si, ids: ids.to_vec(), key: key.clone(), max_tokens, sampler, is_vis, next, use_pc, snaps, bounds, bi: 0, pos: start, cur: 0, last_start: start })
        })();
        match res {
            Ok(t) => { self.admit = Some(t); Ok(()) }
            Err(e) => { self.slots[si].st.vis = None; self.free.push(si); Err(e) }
        }
    }

    /// Prefill up to `max_rows` more prompt rows of the admission in progress (a whole segment at a time when `max_rows` is
    /// `usize::MAX`: the original single-call behaviour). When the prompt is complete the slot is seeded and joins the batch.
    pub fn admit_advance(&mut self, m: &Model, mtp: &Mtp, psc: &Scratch, vis_k: Option<&mut Kernels>, max_rows: usize)
        -> Result<crate::engine::AdmitProgress, String> {
        let mut t = self.admit.take().ok_or("no admission in progress")?;
        let si = t.si;
        let is_vis = t.is_vis;
        let k: &mut Kernels = match vis_k { Some(kv) => { kv.set_rope(self.slots[si].rope.clone()); kv } None => &mut self.kb };
        let s = &mut self.slots[si];
        let res = (|| -> Result<bool, String> {
            let len = t.ids.len();
            let slice = if max_rows == usize::MAX { usize::MAX } else { (max_rows / 64 * 64).max(64) };
            while t.pos < len {
                let seg_end = t.bounds[t.bi];
                let end = if slice == usize::MAX { seg_end } else { (t.pos + slice).min(seg_end) };
                let pos = t.pos;
                let last = end == len;
                t.cur = m.forward(k, &t.ids[pos..end], psc, &mut s.st, None, last)?;
                prime_mtp(mtp, k, m, psc, &mut s.ms, View::new(&t.next), len, pos, end - pos)?;
                t.last_start = pos;
                if end == seg_end {
                    if t.use_pc { t.snaps.push(std::sync::Arc::new(super::prefix::snap_state(&s.st, end))); }
                    t.bi += 1;
                }
                t.pos = end;
                if slice != usize::MAX && t.pos < len { return Ok(false); }   // yield: the server decodes the other sequences now
            }
            if let Some(smp) = t.sampler.as_mut() { t.cur = smp.sample(metal_rt::read_bytes(&psc.logits, VOCAB * 2)); }
            if t.use_pc {
                { let p = k.begin()?; p.finish()?; }   // the queue is serial: the MTP priming passes are done
                s.pc = Some((t.key.clone(), t.cur, super::prefix::mtp_to_host(&s.ms.kv), std::mem::take(&mut t.snaps)));
            }
            // MTP seed row (primed head): the last prompt position with the first generated token -> first draft in ids[1]
            let n0 = seed_rows(len, t.last_start, true);
            let mut shift: Vec<u32> = t.ids[len - n0 + 1..].to_vec();
            shift.push(t.cur);
            unsafe { std::ptr::copy_nonoverlapping(shift.as_ptr(), metal_rt::contents_ptr(&s.ms.sc.ids) as *mut u32, n0) };
            s.dsamp = t.sampler.as_ref().filter(|_| std::env::var("BOZEN_SPEC_ONEHOT").is_err()).map(|x| (x.top_k, x.temp, x.top_p, (x.rng as u32) ^ 0x5bd1_e995));
            let p = k.begin()?;
            mtp.forward(k, &p, n0, &m.embed, v(&s.ms.sc.ids), at(&psc.normed, (len - n0 - t.last_start) * H * 2), len - n0, &mut s.ms.kv, &s.ms.sc)?;
            head(m, mtp, k, &p, s, 0, 1)?;
            p.finish()?;
            Ok(true)
        })();
        if is_vis { k.set_rope(None); }
        let finished = match res {
            Ok(f) => f,
            Err(e) => { self.slots[si].st.vis = None; self.free.push(si); return Err(e); }
        };
        if !finished { self.admit = Some(t); return Ok(crate::engine::AdmitProgress { outs: vec![], done: None }); }
        self.slots[si].st.vis = None;
        let (cur, max_tokens, sampler) = (t.cur, t.max_tokens, t.sampler);
        let s = &mut self.slots[si];
        s.sampler = sampler; s.cur = cur; s.n_gen = 0; s.max_tokens = max_tokens;
        let done = |d: Option<(usize, Option<u32>)>, outs: Vec<SlotOut>| Ok(crate::engine::AdmitProgress { outs, done: d });
        if EOS.contains(&cur) || max_tokens == 0 { self.free.push(si); return done(Some((si, None)), vec![]); }
        s.n_gen = 1;
        if max_tokens <= 1 { self.free.push(si); return done(Some((si, Some(cur))), vec![SlotOut { slot: si, toks: vec![], done: true }]); }
        self.active.push(si);
        done(Some((si, Some(cur))), vec![])
    }

    /// One synchronous batched round for every active sequence; returns the tokens each produced.
    pub fn step(&mut self, m: &Model, mtp: &Mtp) -> Result<Vec<SlotOut>, String> {
        if self.active.is_empty() { return Ok(vec![]); }
        let t0 = std::time::Instant::now();
        let k = &mut self.kb;
        let p = k.begin()?;
        // ---- per sequence: rollback of the previous round, MTP commit + first draft, chained drafts
        let mut rows: Vec<(usize, usize)> = Vec::new();   // (slot, verify rows)
        for &si in &self.active {
            let s = &mut self.slots[si];
            k.set_rope(s.rope.clone());   // the MTP head's rotary positions (image prompts: M-RoPE table)
            s.round_no += 1;
            s.set_id(0, s.cur);
            let ctr0 = (s.round_no as u32) * 8;
            if let Some((a, pd, commit, saved, row0)) = s.pending.take().filter(|_| !skip("mtp")) {
                if a < pd { let pos = s.st.kv[0].len; s.st.rollback(k, &p, a, pos - (pd - a))?; }
                unsafe { std::ptr::copy_nonoverlapping(commit.as_ptr(), metal_rt::contents_ptr(&s.ms.sc.ids) as *mut u32, commit.len()) };
                s.ms.kv.len = saved;
                mtp.forward(k, &p, commit.len(), &m.embed, v(&s.ms.sc.ids), at(&self.sc.normed, row0 * H * 2), saved, &mut s.ms.kv, &s.ms.sc)?;
                head(m, mtp, k, &p, s, 0, ctr0)?;
            }
            let saved = s.ms.kv.len;
            for j in (1..s.depth).filter(|_| !skip("mtp")) {
                let pos = s.ms.kv.len;
                let ob = s.ms.sc.out.clone();
                mtp.forward(k, &p, 1, &m.embed, at(&s.ids, j * 4), v(&ob), pos, &mut s.ms.kv, &s.ms.sc)?;
                head(m, mtp, k, &p, s, j, ctr0 + j as u32)?;
            }
            s.pending = Some((0, s.depth, vec![], saved, 0));   // placeholder: saved MTP length (filled after acceptance)
            rows.push((si, s.depth + 1));
        }
        k.set_rope(None);
        // ---- one verify pass over all sequences' rows
        let mut row0 = Vec::with_capacity(rows.len());
        let mut acc = 0usize;
        for &(_, r) in &rows { row0.push(acc); acc += r; }
        let t = acc;
        let sc = &self.sc;
        for (i, &(si, r)) in rows.iter().enumerate() {
            let s = &mut self.slots[si];
            s.st.set_save_mid(r - 1);
            k.embed(&p, r, H, &m.embed, v(&s.ids), at(&sc.hidden, row0[i] * H * 2))?;
        }
        for li in 0..LAYERS {
            let l = &m.layers[li];
            if li == 0 { k.rmsnorm(&p, t, H, EPS, v(&sc.hidden), l.ln1, v(&sc.normed))?; }
            else { k.rmsnorm_add(&p, t, H, EPS, v(&sc.hidden), v(&sc.mix), l.ln1, v(&sc.normed))?; }
            match &l.mixer {
                Mixer::Gdn(_) if skip("gdn") => {}
                Mixer::Attn(_) if skip("attn") => {}
                Mixer::Gdn(w) => {
                    let g = &sc.gdn;
                    let x = v(&sc.normed);
                    if !(qvnax_route(&w.qkv, t) && k.qvnax_group(&p, &[w.qkv, w.z], false, t, x, &[v(&g.mixed), v(&g.z)])?) {
                        linear(k, &p, &w.qkv, t, x, v(&g.mixed))?;
                        linear(k, &p, &w.z, t, x, v(&g.z))?;
                    }
                    k.qmv2(&p, &w.b, &w.a, t, x, v(&g.b), v(&g.a))?;
                    k.gdn_gates(&p, t, HV, v(&g.a), v(&g.b), w.a_log, w.dt_bias, v(&g.g), v(&g.beta))?;
                    let gi = li - li / ATTN_INTERVAL;
                    p.concurrent("q35b_conv");
                    for (i, &(si, r)) in rows.iter().enumerate() {
                        let st = &mut self.slots[si].st.gdn[gi];
                        let (cin, cout) = (st.cur, 1 - st.cur);
                        let o = row0[i];
                        k.gdn_conv(&p, r, CONV_DIM, 64, at(&g.mixed, o * CONV_DIM * 2), v(&st.conv[cin]), w.conv_w, at(&g.conv_out, o * CONV_DIM * 2), v(&st.conv[cout]), Some((v(&st.conv_mid), r - 1)))?;
                        st.cur = cout;
                    }
                    p.barrier(); p.set_auto_barrier(true);
                    k.gdn_qk_norm(&p, t, CONV_DIM, HK, (DK as f32).powf(-0.5), v(&g.conv_out), v(&g.qkn))?;
                    p.concurrent("q35b_rec");
                    for (i, &(si, r)) in rows.iter().enumerate() {
                        let st = &self.slots[si].st.gdn[gi];
                        let o = row0[i];
                        k.gdn_recurrent(&p, r, CONV_DIM, HK, HV, at(&g.qkn, o * 2 * KEY_DIM * 2), at(&g.conv_out, o * CONV_DIM * 2), at(&g.g, o * HV * 4), at(&g.beta, o * HV * 4),
                                        v(&st.rec), at(&g.y, o * VAL_DIM * 2), Some((v(&st.rec_mid), r - 1)))?;
                    }
                    p.barrier(); p.set_auto_barrier(true);
                    k.gdn_norm_gate(&p, t, HV, EPS, v(&g.y), v(&g.z), w.norm_w, v(&g.normed))?;
                    linear(k, &p, &w.out, t, v(&g.normed), v(&sc.mix))?;
                }
                Mixer::Attn(w) => {
                    let a = &sc.attn;
                    let x = v(&sc.normed);
                    if !(qvnax_route(&w.q, t) && k.qvnax_group(&p, &[w.q, w.k, w.v], false, t, x, &[v(&a.qproj), v(&a.kproj), v(&a.vproj)])?) {
                        linear(k, &p, &w.q, t, x, v(&a.qproj))?;
                        linear(k, &p, &w.k, t, x, v(&a.kproj))?;
                        linear(k, &p, &w.v, t, x, v(&a.vproj))?;
                    }
                    let ai = li / ATTN_INTERVAL;
                    let scale = (HD as f32).powf(-0.5) * std::f32::consts::LOG2_E;
                    // per sequence, side by side: prep (norm, rope, cache write) | partial attention | combine
                    p.concurrent("q35b_attn");
                    for (i, &(si, r)) in rows.iter().enumerate() {
                        let c: &KvCache = &self.slots[si].st.kv[ai];
                        let o = row0[i];
                        let qb = o * NQ * HD * 2;   // this sequence's q block ([NQ][r][HD], head-major within the block)
                        k.set_rope(self.slots[si].rope.clone());
                        k.attn_prep(&p, r, c.cap, c.len, ROPE_THETA, EPS, at(&a.qproj, o * NQ * 2 * HD * 2), at(&a.kproj, o * NKV * HD * 2), at(&a.vproj, o * NKV * HD * 2),
                                    w.q_norm, w.k_norm, at(&a.q, qb), v(&c.k), v(&c.v))?;
                    }
                    k.set_rope(None);
                    p.barrier();
                    let mut nch = vec![0usize; rows.len()];
                    for (i, &(si, r)) in rows.iter().enumerate() {
                        let c: &KvCache = &self.slots[si].st.kv[ai];
                        let qb = row0[i] * NQ * HD * 2;
                        nch[i] = k.attn_gqa_partial_only(&p, c.len, r, c.cap, scale, at(&a.q, qb), v(&c.k), v(&c.v), at(&self.part, i * PART_SEQ))?;
                    }
                    p.barrier();
                    for (i, &(si, r)) in rows.iter().enumerate() {
                        k.attn_rows_combine(&p, nch[i], r, at(&self.part, i * PART_SEQ), at(&a.attn, row0[i] * NQ * HD * 2))?;
                        self.slots[si].st.kv[ai].len += r;
                    }
                    p.barrier(); p.set_auto_barrier(true);
                    k.attn_gate(&p, t, v(&a.attn), v(&a.qproj), v(&a.gated))?;
                    linear(k, &p, &w.o, t, v(&a.gated), v(&sc.mix))?;
                }
            }
            k.rmsnorm_add(&p, t, H, EPS, v(&sc.hidden), v(&sc.mix), l.ln2, v(&sc.normed))?;
            if !skip("mlp") { l.mlp.forward(k, &p, t, v(&sc.normed), &sc.mlp, v(&sc.mix))?; }
        }
        k.rmsnorm_add(&p, t, H, EPS, v(&sc.hidden), v(&sc.mix), m.norm_w, v(&sc.normed))?;
        if !skip("lm") { linear(k, &p, &m.lm_head, t, v(&sc.normed), v(&self.logits))?; }
        for (i, &(si, r)) in rows.iter().enumerate() {
            let s = &self.slots[si];
            let kk = s.sampler.as_ref().map(|x| x.top_k).unwrap_or(1).clamp(1, 64);
            k.logits_topk(&p, r, VOCAB, kk, at(&self.logits, row0[i] * VOCAB * 2), v(&s.vci), v(&s.vcv))?;
        }
        for &(si, _) in &rows { self.slots[si].st.set_save_mid(0); }
        p.finish()?;
        let gpu_wall = t0.elapsed().as_secs_f64();
        // ---- exact acceptance per sequence (the single-user fused loop's test)
        let mut out = Vec::new();
        let mut finished = Vec::new();
        for (i, &(si, r)) in rows.iter().enumerate() {
            let s = &mut self.slots[si];
            let depth = r - 1;
            let drafts = u32s(&s.ids, 1, depth);
            let y: Vec<u32> = (0..r).map(|j| u32s(&s.vci, j * 64, 1)[0]).collect();
            let mut a = 0usize;
            let next;
            if let Some(smp) = s.sampler.as_mut() {
                loop {
                    let (ci, cv) = (u32s(&s.vci, a * 64, 64), f32s(&s.vcv, a * 64, 64));
                    let pdist = smp.dist_cands(&ci, &cv);
                    if a == depth { next = smp.pick(&pdist); break; }
                    let d = drafts[a];
                    let u = smp.next_uniform();
                    if s.dsamp.is_none() {
                        if u <= Sampler::prob_of(&pdist, d) { a += 1; continue; }
                        next = smp.pick(&smp.without(&pdist, d));
                    } else {
                        let (qi, qv) = (u32s(&s.qid, a * 64, 64), f32s(&s.qp, a * 64, 64));
                        let q: Vec<(u32, f32)> = qi.iter().zip(&qv).filter(|(i, _)| **i != u32::MAX).map(|(i, v)| (*i, *v)).collect();
                        if u * Sampler::prob_of(&q, d) <= Sampler::prob_of(&pdist, d) { a += 1; continue; }
                        next = smp.pick(&smp.residual(&pdist, &q));
                    }
                    break;
                }
            } else {
                while a < depth && drafts[a] == y[a] { a += 1; }
                next = y[a];
            }
            for d in 0..=a.min(depth - 1) { s.acc_ema[d] += ((d < a) as u8 as f64 - s.acc_ema[d]) * 0.08; }
            let mut toks = Vec::new();
            let mut done = false;
            for &tok in &drafts[..a] {
                if EOS.contains(&tok) { done = true; break; }
                toks.push(tok); s.n_gen += 1;
                if s.n_gen >= s.max_tokens { done = true; break; }
            }
            if !done {
                if EOS.contains(&next) { done = true; }
                else { toks.push(next); s.n_gen += 1; if s.n_gen >= s.max_tokens { done = true; } }
            }
            let saved = s.pending.take().map(|x| x.3).unwrap_or(0);
            let mut commit: Vec<u32> = drafts[..a].to_vec();
            commit.push(next);
            s.pending = Some((a, depth, commit, saved, row0[i]));
            s.cur = next;
            out.push(SlotOut { slot: si, toks, done });
            if done { finished.push(si); }
        }
        if std::env::var("BOZEN_TIMING").is_ok() {
            let n: usize = out.iter().map(|o| o.toks.len()).sum();
            eprintln!("[q35 batch B={} rows {t}: {:.2} ms/round, {n} tokens, {:.0} tok/s]", rows.len(), gpu_wall * 1e3, n as f64 / gpu_wall);
        }
        for si in finished {
            // the sequence's prompt prefix into the cache (state snapshots taken during admission)
            if let Some((key, first, mk, snaps)) = self.slots[si].pc.take() { super::prefix::insert(&key, first, &self.slots[si].st, mk, snaps); }
            self.active.retain(|&x| x != si); self.free.push(si);
        }
        // depth policy (one depth for the whole batch): maximize expected tokens of all running sequences per measured
        // round cost at the resulting row count. Rows of every sequence share the weight stream, so the cost depends on
        // the TOTAL rows (and steps where the kernel route changes), not on one sequence's depth.
        let c = &mut self.cost[t];
        *c += (gpu_wall * 1e3 - *c) * 0.2;
        let bn = self.active.len();
        if bn > 0 {
            let fixed = std::env::var("BOZEN_SPEC_DEPTH").ok().map(|_| super::spec::depth());
            let explore = self.slots[self.active[0]].round_no % 24 == 0;
            let mut best = (0f64, self.depth);
            for d in 1..VERIFY_ROWS {
                let tt = bn * (d + 1);
                if tt > MAX_T { break; }
                let e: f64 = self.active.iter().map(|&si| { let a = &self.slots[si].acc_ema; let (mut e, mut pr) = (1f64, 1f64); for j in 0..d { pr *= a[j]; e += pr; } e }).sum();
                let r = e / self.cost[tt];
                if r > best.0 { best = (r, d); }
            }
            // every 24 rounds try a neighbour depth so its cost entry stays measured
            let d = fixed.unwrap_or(if explore { if best.1 > 1 && (self.slots[self.active[0]].round_no / 24) % 2 == 0 { best.1 - 1 } else { (best.1 + 1).min(VERIFY_ROWS - 1) } } else { best.1 });
            self.depth = d;
            for &si in &self.active { self.slots[si].depth = d; }
        }
        Ok(out)
    }
}
