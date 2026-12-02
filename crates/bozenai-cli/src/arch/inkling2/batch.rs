//! Inkling 2 multi-sequence speculative decoding (`serve --concurrency N`) on the `inkling2_b` kernel set.
//!
//! Every round: each sequence's rollback of its rejected verify rows, its drafter context and its DSpark draft (all
//! sequences side by side, stage by stage), then ONE verify forward over the rows of all sequences (sequence s owns
//! rows row0[s] .. row0[s] + r[s]): norms, projections, loop controllers, router, experts and the LM head read their
//! weights once for all rows; KV preparation, attention and the short convolutions run per sequence on its own state
//! (one dependency level for all sequences). The host then applies the exact acceptance test per sequence (greedy
//! match or the Leviathan rejection test against the draft distribution), as `generate_spec` does.
//!
//! Slot state: global-attention visits keep `cap` KV rows, sliding-window visits a ring of `KV_RING` rows (the batch
//! kernel copies address KV rows through `kmask`). Admission prefills into the slot (chunks of <= RING_CHUNK rows)
//! through the shared prompt-prefix cache.
use super::dspark::DSpark;
use super::*;
use crate::engine::SlotOut;

pub const MAX_B: usize = 8;
/// Drafts per round (the single-user default maximum).
pub const MAX_DEPTH: usize = 5;
pub const MAX_T: usize = MAX_B * (MAX_DEPTH + 1);
/// Attention partials per verify row: 24 heads x up to 512 splits x (128 + 2) floats.
const PART_ROW: usize = 24 * 512 * 130 * 4;

pub struct InkSlot {
    st: State,
    ds: DSpark<'static>,
    sampler: Option<Sampler>,
    /// the token the next round drafts after (already emitted)
    next: u32,
    /// rows of the last verify the drafter has not seen yet (accepted drafts + the bonus row's input)
    pending: usize,
    /// (rows, kept rows) of the last verify when drafts were rejected
    undo: Option<(usize, usize)>,
    /// first row of this sequence in the last verify
    row0: usize,
    /// conditional acceptance rate per draft position (EMA)
    pacc: [f64; 7],
    n_gen: usize,
    max_tokens: usize,
}

/// An admission being prefilled slice by slice (`admit_begin` / `admit_advance`).
struct Admit { si: usize, ids: Vec<u32>, max_tokens: usize, sampler: Option<Sampler>, task: super::PrefillTask }

pub struct InkBatch {
    pub kb: Kernels,
    stage: super::dspark::DStage,
    sc: Scratch,
    part: Buffer,
    slots: Vec<InkSlot>,
    active: Vec<usize>,
    free: Vec<usize>,
    /// prompt-prefix cache shared by all slots
    pub prefix: prefix::PrefixCache,
    pub cap: usize,
    /// measured round wall time (ms) by [sequences][depth] (EMA)
    cost: Vec<Vec<f64>>,
    timing: bool,
    admit: Option<Admit>,
}

fn at(b: &Buffer, off: usize) -> View<'_> { View { buf: b, offset: off } }
/// Drafter: all sequences' rows through shared products (BOZEN_INKB_DRAFT_SEQ=1: one drafter after another per stage).
fn batched_draft() -> bool { static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *V.get_or_init(|| std::env::var("BOZEN_INKB_DRAFT_SEQ").is_err()) }

impl InkBatch {
    pub fn new(dev: &Device, ds: &DSpark<'static>, n: usize, cap: usize) -> Result<Self, String> {
        if !(1..=MAX_B).contains(&n) { return Err(format!("--concurrency must be 1..={MAX_B} for Inkling 2")); }
        let mut slots = Vec::with_capacity(n);
        for _ in 0..n {
            slots.push(InkSlot { st: State::new_ring(dev, cap)?, ds: ds.fork(dev)?, sampler: None, next: 0, pending: 0, undo: None, row0: 0,
                                 pacc: [0.6, 0.55, 0.5, 0.5, 0.45, 0.45, 0.4], n_gen: 0, max_tokens: 0 });
        }
        let gb = slots.iter().map(|s| s.st.bytes()).sum::<usize>() as f64 / 1e9;
        eprintln!("[inkling batch: {n} slots x {cap} tokens, {gb:.1} GB of KV / conv state]");
        // prior round costs: the single-user cycle (13.5 + 2 d ms) plus a share per extra sequence
        let cost = (0..=MAX_B).map(|b| (0..=MAX_DEPTH).map(|d| 13.5 + 2.0 * d as f64 + (b.max(1) - 1) as f64 * (2.5 + 0.8 * d as f64)).collect()).collect();
        Ok(Self {
            kb: Kernels::new_batch(dev.clone()),
            stage: super::dspark::DStage::new(dev, n, ds.nv())?,
            sc: Scratch::new_rows(dev, cap, MAX_T, MAX_T)?,
            part: dev.alloc(MAX_T * PART_ROW)?,
            slots, active: Vec::new(), free: (0..n).rev().collect(),
            prefix: prefix::PrefixCache::default(), cap, cost,
            timing: std::env::var("BOZEN_TIMING").is_ok(),
            admit: None,
        })
    }
    pub fn slots(&self) -> usize { self.slots.len() }
    pub fn has_free(&self) -> bool { !self.free.is_empty() }
    pub fn active(&self) -> usize { self.active.len() }

    /// Prefill a new sequence into a free slot (prefix cache, drafter context); returns (slot, first token or None when
    /// the sequence ended at once).
    pub fn admit(&mut self, model: &Model<'static>, psc: &Scratch, ids: &[u32], max_tokens: usize, sampling: Option<(f32, f32, u32, u32)>)
        -> Result<(usize, Option<u32>, Vec<SlotOut>), String> {
        self.admit_vis(model, psc, ids, max_tokens, sampling, None)
    }
    /// `admit` with image features: (feature rows, placeholder positions, prefix-cache key, cache boundary).
    pub fn admit_vis(&mut self, model: &Model<'static>, psc: &Scratch, ids: &[u32], max_tokens: usize, sampling: Option<(f32, f32, u32, u32)>,
                     vis: Option<(Buffer, Vec<u32>, Vec<u32>, Option<usize>)>) -> Result<(usize, Option<u32>, Vec<SlotOut>), String> {
        self.admit_begin(ids, max_tokens, sampling, vis)?;
        loop {
            let p = self.admit_advance(model, psc, usize::MAX)?;
            if let Some((si, first)) = p.done { return Ok((si, first, p.outs)); }
        }
    }

    pub fn admitting(&self) -> bool { self.admit.is_some() }

    /// Start an admission: reserve a slot, restore the longest cached prefix, plan the prefill. `admit_advance` then prefills
    /// the rest a slice at a time and finishes the slot.
    pub fn admit_begin(&mut self, ids: &[u32], max_tokens: usize, sampling: Option<(f32, f32, u32, u32)>,
                       vis: Option<(Buffer, Vec<u32>, Vec<u32>, Option<usize>)>) -> Result<(), String> {
        if self.admit.is_some() { return Err("an admission is already in progress".into()); }
        if ids.is_empty() { return Err("empty prompt".into()); }
        if ids.len() + max_tokens + MAX_DEPTH + 8 > self.cap {
            return Err(format!("prompt of {} tokens plus max_tokens exceeds the per-slot context of {}", ids.len(), self.cap));
        }
        let si = self.free.pop().ok_or("no free slot")?;
        let s = &mut self.slots[si];
        s.st.reset(); s.ds.reset();
        s.st.key = None; s.st.boundary = None; s.st.vis = None;
        if let Some((feat, positions, key, boundary)) = vis { s.st.vis = Some((feat, positions)); s.st.key = Some(key); s.st.boundary = boundary; }
        let mut sampler = sampling.map(|(temp, top_p, top_k, seed)| Sampler { temp, top_k: top_k as usize, top_p, rng: (seed as u64) | 1 })
            .filter(|x| x.temp > 0.0 && x.top_k != 1);
        if let Some(x) = sampler.as_mut() { x.top_k = if x.top_k == 0 { 32 } else { x.top_k.min(32) }; }
        std::mem::swap(&mut self.prefix, &mut s.st.prefix);
        let task = super::prefill_begin(Some(&mut s.ds), &mut s.st, ids, sampler.is_none());
        std::mem::swap(&mut self.prefix, &mut s.st.prefix);
        s.st.key = None; s.st.boundary = None;
        self.admit = Some(Admit { si, ids: ids.to_vec(), max_tokens, sampler, task });
        Ok(())
    }

    /// Prefill up to `max_rows` more prompt rows of the admission in progress (`usize::MAX`: everything left in whole chunks, the
    /// original single-call behaviour). When the prompt is complete the first token is picked and the slot joins the batch.
    pub fn admit_advance(&mut self, model: &Model<'static>, psc: &Scratch, max_rows: usize) -> Result<crate::engine::AdmitProgress, String> {
        let mut t = self.admit.take().ok_or("no admission in progress")?;
        let si = t.si;
        let s = &mut self.slots[si];
        std::mem::swap(&mut self.prefix, &mut s.st.prefix);
        let r = super::prefill_advance(model, Some(&mut s.ds), &mut self.kb, psc, &mut s.st, &t.ids, &mut t.task, max_rows);
        std::mem::swap(&mut self.prefix, &mut s.st.prefix);
        let finished = match r {
            Ok(f) => f,
            Err(e) => { s.st.vis = None; s.st.key = None; s.st.boundary = None; self.free.push(si); return Err(e); }
        };
        if !finished { self.admit = Some(t); return Ok(crate::engine::AdmitProgress { outs: vec![], done: None }); }
        s.st.vis = None; s.st.key = None; s.st.boundary = None;
        let (max_tokens, mut sampler) = (t.max_tokens, t.sampler);
        let row = logit_row(t.task.last_rows);
        let first = match sampler.as_mut() {
            Some(smp) => {
                let bytes = metal_rt::read_bytes(&psc.logits_sliced, (row + 1) * UNPADDED * 2);
                let d = smp.dist(&bytes[row * UNPADDED * 2..]);
                smp.pick(&d)
            }
            None => unsafe { *(metal_rt::contents_ptr(&psc.picks) as *const u32).add(row) },
        };
        s.sampler = sampler;
        s.next = first; s.pending = 0; s.undo = None; s.row0 = 0;
        s.pacc = [0.6, 0.55, 0.5, 0.5, 0.45, 0.45, 0.4];
        s.n_gen = 1; s.max_tokens = max_tokens;
        let done = |d: Option<u32>| Ok(crate::engine::AdmitProgress { outs: vec![], done: Some((si, d)) });
        if first == EOS { self.free.push(si); return done(None); }
        if s.n_gen >= max_tokens { self.free.push(si); } else { self.active.push(si); }
        done(Some(first))
    }

    /// One round for every active sequence; tokens produced per slot.
    pub fn step(&mut self, model: &Model<'static>) -> Result<Vec<SlotOut>, String> {
        if self.active.is_empty() { return Ok(Vec::new()); }
        let tc = std::time::Instant::now();
        let act = self.active.clone();
        let nb = act.len();
        // depth (one per batch): maximize the expected tokens of all sequences per measured round time
        let fixed: Option<usize> = std::env::var("BOZEN_INK_DEPTH").ok().and_then(|v| v.parse().ok());
        let depth = fixed.map(|f| f.clamp(1, MAX_DEPTH)).unwrap_or_else(|| {
            let (mut best, mut bd) = (0.0f64, 1usize);
            for d in 1..=MAX_DEPTH {
                let e: f64 = act.iter().map(|&si| {
                    let s = &self.slots[si];
                    let (mut e, mut run) = (1.0f64, 1.0f64);
                    for i in 0..d.min(s.max_tokens - s.n_gen) { run *= s.pacc[i]; e += run; }
                    e
                }).sum();
                let r = e / self.cost[nb][d];
                if r > best { best = r; bd = d; }
            }
            bd
        });
        // rows per sequence: the drafts it can still use + the anchor row
        let mut rows = Vec::with_capacity(nb);
        let mut acc = 0usize;
        for &si in &act {
            let s = &self.slots[si];
            let d = depth.min(s.max_tokens - s.n_gen).max(1);
            rows.push((si, acc, d + 1));
            acc += d + 1;
        }
        let t = acc;
        let k = &mut self.kb;
        // ---- pass A: rollbacks, drafter context of the last verify's committed rows, drafts
        let pa = k.begin()?;
        pa.concurrent("inkb_undo");
        for &si in &act {
            let s = &mut self.slots[si];
            if let Some((tt, keep)) = s.undo.take() {
                for vs in &mut s.st.visits {
                    vs.len -= tt - keep;
                    k.copy8(&pa, at(&vs.snap, (keep - 1) * CONV_LEN), v(&vs.conv), CONV_LEN)?;
                }
            }
        }
        pa.barrier();
        pa.set_auto_barrier(true);
        {
            let mut ctx_rows = Vec::new();
            let mut ctx_ds: Vec<&mut DSpark<'static>> = Vec::new();
            for (si, s) in self.slots.iter_mut().enumerate() {
                if act.contains(&si) && s.pending > 0 { ctx_rows.push((s.row0, s.pending)); ctx_ds.push(&mut s.ds); }
            }
            if batched_draft() { DSpark::context_batched(&mut ctx_ds, &self.stage, k, &pa, &self.sc, &ctx_rows)?; }
            else { DSpark::context_multi(&mut ctx_ds, k, &pa, &self.sc, &ctx_rows)?; }
        }
        let mut anchors = Vec::with_capacity(nb);
        let mut samps = Vec::with_capacity(nb);
        for (i, &si) in act.iter().enumerate() {
            let s = &mut self.slots[si];
            anchors.push(s.next);
            samps.push(s.sampler.as_mut().map(|x| (x.temp, x.top_p, x.top_k, x.next_f32().to_bits() ^ (i as u32).wrapping_mul(0x9e37_79b9))));
        }
        {
            let mut dsv: Vec<&mut DSpark<'static>> = Vec::new();
            for (si, s) in self.slots.iter_mut().enumerate() { if act.contains(&si) { dsv.push(&mut s.ds); } }
            // `act` order: slots iterate in index order, so sort the per-sequence inputs the same way
            let mut order: Vec<usize> = (0..nb).collect();
            order.sort_by_key(|&i| act[i]);
            let anc: Vec<u32> = order.iter().map(|&i| anchors[i]).collect();
            let smp: Vec<_> = order.iter().map(|&i| samps[i]).collect();
            if batched_draft() { DSpark::draft_batched(&mut dsv, &self.stage, k, &pa, model, &anc, depth, &smp)?; }
            else { DSpark::draft_multi(&mut dsv, k, &pa, model, &anc, depth, &smp)?; }
        }
        for (i, &(si, row0, r)) in rows.iter().enumerate() {
            let s = &self.slots[si];
            unsafe { *(metal_rt::contents_ptr(&self.sc.ids) as *mut u32).add(row0) = anchors[i] };
            k.copy8(&pa, v(&s.ds.tokens), at(&self.sc.ids, (row0 + 1) * 4), (r - 1) * 4)?;
        }
        let ha = pa.commit();
        // ---- pass B: one verify forward over all rows
        let sampled_any = act.iter().any(|&si| self.slots[si].sampler.is_some());
        let mut segs: Vec<(usize, usize, &mut State)> = Vec::with_capacity(nb);
        {
            let mut by_slot: Vec<Option<&mut State>> = self.slots.iter_mut().map(|s| Some(&mut s.st)).collect();
            for &(si, row0, r) in &rows { segs.push((row0, r, by_slot[si].take().unwrap())); }
        }
        let pb = encode_verify(model, k, &self.sc, &self.part, &mut segs, t)?;
        drop(segs);
        if sampled_any {
            for &(si, row0, r) in &rows {
                if let Some(smp) = &self.slots[si].sampler {
                    k.topk_rows(&pb, at(&self.sc.logits_sliced, row0 * UNPADDED * 2), at(&self.sc.cidx, row0 * 64 * 4), at(&self.sc.cval, row0 * 64 * 4),
                                UNPADDED, smp.top_k, r, false)?;
                }
            }
        }
        let gv = pb.finish_timed()?;
        let ga = ha.wait()?;
        // ---- exact acceptance per sequence
        let picks = |row: usize| -> u32 { unsafe { *(metal_rt::contents_ptr(&self.sc.picks) as *const u32).add(row) } };
        let cands = |row: usize, kk: usize, smp: &Sampler| -> Vec<(u32, f32)> {
            let (ci, cv) = (metal_rt::contents_ptr(&self.sc.cidx) as *const u32, metal_rt::contents_ptr(&self.sc.cval) as *const f32);
            let ids: Vec<u32> = (0..kk).map(|j| unsafe { *ci.add(row * 64 + j) }).collect();
            let vals: Vec<f32> = (0..kk).map(|j| unsafe { *cv.add(row * 64 + j) }).collect();
            smp.dist_cands(&ids, &vals)
        };
        let mut out = Vec::with_capacity(nb);
        let mut finished = Vec::new();
        let mut produced = 0usize;
        for &(si, row0, r) in &rows {
            let d = r - 1;
            let drafts = self.slots[si].ds.read_tokens(d);
            let mut a = 0usize;
            let slot = &mut self.slots[si];
            let bonus = match slot.sampler.as_mut() {
                Some(smp) => {
                    let kk = smp.top_k;
                    let mut bonus = None;
                    while a < d {
                        let (pd, qd) = (cands(row0 + a, kk, smp), slot.ds.draft_dist(a));
                        let (px, qx) = (Sampler::prob_of(&pd, drafts[a]), Sampler::prob_of(&qd, drafts[a]));
                        if qx > 0.0 && smp.next_f32() < (px / qx).min(1.0) { a += 1; continue; }
                        bonus = Some(smp.pick(&smp.residual(&pd, &qd)));
                        break;
                    }
                    bonus.unwrap_or_else(|| { let pd = cands(row0 + d, kk, smp); smp.pick(&pd) })
                }
                None => {
                    while a < d && picks(row0 + a) == drafts[a] { a += 1; }
                    picks(row0 + a)
                }
            };
            let s = &mut self.slots[si];
            if a < d { s.undo = Some((r, a + 1)); }
            for i in 0..d.min(a + 1) { s.pacc[i] = 0.9 * s.pacc[i] + 0.1 * (i < a) as u8 as f64; }
            s.pending = a + 1;
            s.row0 = row0;
            let mut toks = Vec::with_capacity(a + 1);
            let mut done = false;
            for &tok in &drafts[..a] {
                if tok == EOS { done = true; break; }
                toks.push(tok); s.n_gen += 1;
                if s.n_gen >= s.max_tokens { done = true; break; }
            }
            if !done {
                if bonus == EOS { done = true; } else { toks.push(bonus); s.n_gen += 1; if s.n_gen >= s.max_tokens { done = true; } }
            }
            s.next = bonus;
            produced += toks.len();
            out.push(SlotOut { slot: si, toks, done });
            if done { finished.push(si); }
        }
        let wall = tc.elapsed().as_secs_f64() * 1e3;
        let c = &mut self.cost[nb][depth];
        *c = 0.8 * *c + 0.2 * wall;
        if self.timing {
            eprintln!("[inkling batch] B={nb} d={depth} rows {t}: draft gpu {:.2} ms, verify gpu {:.2} ms, round {wall:.2} ms, {produced} tokens ({:.0} tok/s)",
                      ga * 1e3, gv * 1e3, produced as f64 / wall * 1e3);
        }
        for si in finished { self.active.retain(|&x| x != si); self.free.push(si); }
        Ok(out)
    }
}

/// The verify forward over the rows of several sequences (row0, rows, state) in one command buffer: `t` rows in
/// `sc.ids`, greedy picks per row in `sc.picks`, logits in `sc.logits_sliced`, the drafter's taps / final norm rows.
fn encode_verify(model: &Model<'static>, k: &mut Kernels, sc: &Scratch, part: &Buffer, segs: &mut [(usize, usize, &mut State)], t: usize) -> Result<Pass, String> {
    assert!(t >= 1 && t <= MAX_T);
    for (_, r, st) in segs.iter() {
        if st.visits[0].len + r > st.cap { return Err(format!("sequence longer than the allocated context ({})", st.cap)); }
    }
    let p = k.begin()?;
    k.embed8(&p, &model.embed, v(&sc.ids), v(&sc.res), t)?;
    k.rmsnorm(&p, v(&sc.res), model.embed_norm, v(&sc.x), H, t, EPS)?;
    let (mut nblocks, mut prelude_len, mut saved, mut pass_start) = (0usize, 0usize, false, None::<usize>);
    for (visit, &idx) in schedule().iter().enumerate() {
        if idx == LOOP_CORE.0 {
            if !saved {
                prelude_len = nblocks; saved = true;
                k.copy8(&p, v(&sc.x), v(&sc.prelude), t * H * 2)?;
            } else {
                let bank: Vec<View<'_>> = (prelude_len + 1..nblocks).map(|i| sc.block(i)).collect();
                for li in LOOP_CORE.0..LOOP_CORE.1 {
                    let q = model.layers[li].loop_query.ok_or("loop query")?;
                    k.attn_res_rows(&p, &bank, v(&sc.x), q, at(&sc.msgs, (li - LOOP_CORE.0) * 4 * t * H * 4), 4, EPS, t)?;
                }
                k.copy8(&p, v(&sc.prelude), v(&sc.x), t * H * 2)?;
                nblocks = prelude_len;
                pass_start = Some(visit);
            }
        }
        if let Some(ti) = TAP_VISITS.iter().position(|&tv| tv == visit) {
            k.copy8(&p, v(&sc.x), at(&sc.taps, ti * ik::PREFILL_ROWS * H * 2), t * H * 2)?;
        }
        let messages = match pass_start { Some(s0) if visit >= s0 && is_core(idx) => Some(idx - LOOP_CORE.0), _ => None };
        layer_batch(model, k, &p, sc, part, segs, idx, visit, nblocks, messages, t)?;
        if idx % Q_GROUPS == 0 { nblocks += 1; }
    }
    k.attn_res_rows(&p, &sc.blocks(nblocks), v(&sc.x), model.final_query, v(&sc.h32), 1, EPS, t)?;
    k.rmsnorm_f32(&p, v(&sc.h32), model.norm, v(&sc.fin), H, t, EPS)?;
    model.mm(k, &p, &model.lm_head, t, v(&sc.fin), v(&sc.logits))?;
    for r in 0..t { k.softcap_slice(&p, at(&sc.logits, r * VOCAB * 2), at(&sc.logits_sliced, r * UNPADDED * 2), UNPADDED)?; }
    k.argmax_rows(&p, v(&sc.logits_sliced), v(&sc.picks), UNPADDED, t)?;
    Ok(p)
}

/// One visit over all rows: weights once for all rows, per-sequence state work side by side.
#[allow(clippy::too_many_arguments)]
fn layer_batch(model: &Model<'static>, k: &mut Kernels, p: &Pass, sc: &Scratch, part: &Buffer, segs: &mut [(usize, usize, &mut State)],
               idx: usize, visit: usize, nblocks: usize, messages: Option<usize>, t: usize) -> Result<(), String> {
    let l = &model.layers[idx];
    let sliding = is_sliding(idx);
    let boundary = idx % Q_GROUPS == 0;
    let th = t * H;
    let qrows = if sliding { 1 } else { 3 };
    p.concurrent("inkb");
    match l.attn_query {
        Some(aq) => k.attn_res_rows(p, &sc.blocks(nblocks), v(&sc.x), aq, v(&sc.parts), qrows, EPS, t)?,
        None => k.copy8(p, v(&sc.x), v(&sc.parts), th * 2)?,
    }
    p.barrier();
    if let Some(slot) = messages {
        let (down, gf) = (l.loop_down.ok_or("loop_down")?, l.loop_gf.ok_or("loop_gain_forget")?);
        for i in 0..3 {
            let s = i.min(qrows - 1);
            k.loop_ctl_rows(p, at(&sc.parts, s * th * 4), at(&sc.msgs, (slot * 4 + i) * th * 4),
                            View { buf: down.buf, offset: down.offset + i * 2 * H * LOOP_RANK * 4 },
                            View { buf: gf.buf, offset: gf.offset + i * LOOP_RANK * 2 * H * 4 },
                            at(&sc.ctl, i * th * 4), LOOP_RANK, t)?;
        }
        p.barrier();
    }
    let src = if messages.is_some() { v(&sc.ctl) } else { v(&sc.parts) };
    let is_f32 = messages.is_some() || l.attn_query.is_some();
    let norm_w = |i: usize| -> View<'_> { match &l.attn { Attn::Local { norm, .. } => *norm, Attn::Global { qn, kn, vn, .. } => [*qn, *kn, *vn][i] } };
    for i in 0..3 {
        let dst = at(&sc.normed, i * th * 2);
        if is_f32 { k.rmsnorm_f32(p, View { buf: src.buf, offset: src.offset + i.min(qrows - 1) * th * 4 }, norm_w(i), dst, H, t, EPS)?; }
        else { k.rmsnorm(p, v(&sc.parts), norm_w(i), dst, H, t, EPS)?; }
    }
    p.barrier();
    let nq = at(&sc.normed, 0);
    let nk = at(&sc.normed, th * 2);
    let nv = at(&sc.normed, 2 * th * 2);
    let (qp, kp, vp, rp, gp, sp) = match &l.attn {
        Attn::Local { in_proj, .. } => (slice(in_proj, 0, 3072), slice(in_proj, 3072, 1024), slice(in_proj, 4096, 1024),
                                        slice(in_proj, 5120, 384), slice(in_proj, 5504, 3072), slice(in_proj, 8576, 24)),
        Attn::Global { q_proj, k_proj, v_proj, .. } => (slice(q_proj, 0, 3072), slice(k_proj, 0, 1024), slice(v_proj, 0, 1024),
                                                       slice(q_proj, 3072, 384), slice(q_proj, 3456, 3072), slice(q_proj, 6528, 24)),
    };
    model.mm(k, p, &qp, t, nq, v(&sc.pq))?;
    model.mm(k, p, &kp, t, nk, v(&sc.pk))?;
    model.mm(k, p, &vp, t, nv, v(&sc.pv))?;
    model.mm(k, p, &rp, t, nq, v(&sc.pr))?;
    model.mm(k, p, &gp, t, nq, v(&sc.pgate))?;
    model.mm(k, p, &sp, t, nq, v(&sc.psink))?;
    if let Attn::Global { k_proj, v_proj, .. } = &l.attn {
        model.mm(k, p, &slice(k_proj, 1024, 32), t, nk, v(&sc.dynk))?;
        model.mm(k, p, &slice(v_proj, 1024, 32), t, nv, v(&sc.dynv))?;
    }
    p.barrier();
    // ---- per sequence: K/V conv + clip/norm + cache append, query clip + relative band
    let thr = 22.627416f32;
    let (w, has_dyn) = match &l.attn {
        Attn::Local { k_conv, v_conv, .. } => ((*k_conv, *v_conv), false),
        Attn::Global { k_static, v_static, .. } => ((*k_static, *v_static), true),
    };
    for (row0, r, st) in segs.iter() {
        let vs = &st.visits[visit];
        k.kmask = vs.kmask;
        let dynw = has_dyn.then(|| (at(&sc.dynk, row0 * 32 * 2), at(&sc.dynv, row0 * 32 * 2)));
        let snapv = Some((at(&vs.snap, CONV_OFF[0]), at(&vs.snap, CONV_OFF[1]), CONV_LEN / 4));
        k.kv_prep(p, at(&sc.pk, row0 * 1024 * 2), at(&sc.pv, row0 * 1024 * 2), at(&vs.conv, CONV_OFF[0]), at(&vs.conv, CONV_OFF[1]), w, dynw,
                  v(&vs.kc), v(&vs.vc), snapv, *r, vs.len, thr)?;
        k.qr_prep(p, at(&sc.pq, row0 * 3072 * 2), l.q_scale, at(&sc.q2, row0 * 3072 * 2), at(&sc.pr, row0 * 384 * 2), l.r_scale, l.rel_proj,
                  at(&sc.band, row0 * 24 * EXTENT * 4), *r, EXTENT, thr, 8.0)?;
    }
    p.barrier();
    // ---- per sequence attention: split-key partials, then the combine with sink + output gate
    static A3: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let a3 = *A3.get_or_init(|| std::env::var("BOZEN_INK_ATTN3_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(4096));
    static KS3: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let ks3 = *KS3.get_or_init(|| std::env::var("BOZEN_INK_KS3").ok().and_then(|v| v.parse().ok()).unwrap_or(256));
    let (alpha, win) = if sliding { (0.0, SLIDING) } else { (0.1, 0) };
    let mut nsplits = Vec::with_capacity(segs.len());
    for (row0, r, st) in segs.iter() {
        let vs = &st.visits[visit];
        let pos = vs.len;
        let nkeys = if sliding { (pos + r).min(SLIDING) } else { pos + r };
        k.kmask = vs.kmask;
        k.attn_v3 = nkeys > a3;
        let nsplit = if k.attn_v3 { nkeys.div_ceil(ks3).clamp(1, 512) } else { nkeys.div_ceil(ksplit()).clamp(1, 64) };
        nsplits.push(nsplit);
        k.attn_dec2_part(p, at(&sc.q2, row0 * 3072 * 2), v(&vs.kc), v(&vs.vc), at(&sc.band, row0 * 24 * EXTENT * 4), at(part, row0 * PART_ROW),
                         pos + 1, EXTENT, win, alpha, 8192.0, (128f32).sqrt().recip(), nsplit, *r)?;
    }
    p.barrier();
    for ((row0, r, _), &nsplit) in segs.iter().zip(&nsplits) {
        k.attn_dec2_comb(p, at(part, row0 * PART_ROW), at(&sc.psink, row0 * 24 * 2), at(&sc.gated, row0 * 3072 * 2), nsplit, *r,
                         Some(at(&sc.pgate, row0 * 3072 * 2)))?;
    }
    k.kmask = u32::MAX;
    p.barrier();
    model.mm(k, p, &l.o_proj, t, v(&sc.gated), v(&sc.o_out))?;
    if boundary { k.copy8(p, v(&sc.x), sc.block(nblocks), th * 2)?; }
    p.barrier();
    // ---- per sequence attention-output short conv (+ residual), states after every row to the snapshots
    let sq5 = 5f32.sqrt();
    for (row0, r, st) in segs.iter() {
        let vs = &st.visits[visit];
        let res = (!boundary).then(|| at(&sc.x, row0 * H * 2));
        k.sconv_x(p, at(&sc.o_out, row0 * H * 2), at(&vs.conv, CONV_OFF[2]), l.attn_conv, res, at(&sc.res, row0 * H * 2), at(&vs.snap, CONV_OFF[2]),
                  H, *r, sq5, CONV_LEN / 4, None)?;
    }
    p.barrier();
    for (_, r, st) in segs.iter() {
        let vs = &st.visits[visit];
        k.copy8(p, at(&vs.snap, (r - 1) * CONV_LEN + CONV_OFF[2]), at(&vs.conv, CONV_OFF[2]), 3 * H * 4)?;
    }
    let nblk = nblocks + boundary as usize;
    // ---- MLP (the conv-state copies above share this level)
    k.attn_res_rows(p, &sc.blocks(nblk), v(&sc.res), l.mlp_query, v(&sc.h32), 1, EPS, t)?;
    p.barrier();
    if let Some(slot) = messages {
        let (down, gf) = (l.loop_down.ok_or("loop_down")?, l.loop_gf.ok_or("loop_gain_forget")?);
        k.loop_ctl_rows(p, v(&sc.h32), at(&sc.msgs, (slot * 4 + 3) * th * 4),
                        View { buf: down.buf, offset: down.offset + 3 * 2 * H * LOOP_RANK * 4 },
                        View { buf: gf.buf, offset: gf.offset + 3 * LOOP_RANK * 2 * H * 4 }, v(&sc.h32), LOOP_RANK, t)?;
        p.barrier();
    }
    let fused = k.router_fused(p, v(&sc.h32), l.mlp_norm, v(&sc.mlp_normed), l.router_w, l.router_b, v(&sc.inds), v(&sc.wts), E, ROUTE_SCALE, t, l.experts.w13)?;
    if !fused {
        k.rmsnorm_f32(p, v(&sc.h32), l.mlp_norm, v(&sc.mlp_normed), H, t, EPS)?;
        p.barrier();
        k.router_rows(p, v(&sc.mlp_normed), l.router_w, l.router_b, v(&sc.inds), v(&sc.wts), E, TOPK, ROUTE_SCALE, t)?;
    }
    p.barrier();
    // experts: grouped GEMMs above GEMM_MIN rows, expert-ordered kernels (each expert's weights once for all of its
    // rows) from ROWS_MIN rows, else per (row, expert) pair (dev knobs INKB_MOE_GEMM_MIN / INKB_MOE_ROWS_MIN)
    static GM: std::sync::OnceLock<(usize, usize)> = std::sync::OnceLock::new();
    let (gemm_min, rows_min) = *GM.get_or_init(|| {
        let e = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
        (e("INKB_MOE_GEMM_MIN", 28), e("INKB_MOE_ROWS_MIN", usize::MAX))
    });
    if t >= gemm_min {
        k.moe_prefill(p, l.experts.fmt, v(&sc.mlp_normed), l.experts.w13, l.experts.s13, l.experts.g13, l.experts.w2, l.experts.s2, l.experts.g2,
                      v(&sc.inds), v(&sc.route), t, INTER, TOPK, E, GATE_CAP, UP_CAP)?;
    } else if t >= rows_min && t <= ik::MAX_ROWS {
        k.moe_rows(p, l.experts.fmt, v(&sc.mlp_normed), l.experts.w13, l.experts.s13, l.experts.g13, l.experts.w2, l.experts.s2, l.experts.g2,
                   v(&sc.inds), v(&sc.act), v(&sc.route), INTER, t * TOPK, TOPK, E, GATE_CAP, UP_CAP)?;
    } else {
        k.moe_act(p, l.experts.fmt, v(&sc.mlp_normed), l.experts.w13, l.experts.s13, l.experts.g13, v(&sc.inds), v(&sc.act), INTER, H, t * TOPK, TOPK, GATE_CAP, UP_CAP)?;
        p.barrier();
        k.moe_down(p, l.experts.fmt, v(&sc.act), l.experts.w2, l.experts.s2, l.experts.g2, v(&sc.inds), v(&sc.route), H, INTER, t * TOPK, TOPK)?;
    }
    p.barrier();
    // ---- per sequence MLP short conv over the weighted expert sum (+ residual) -> x
    for (row0, r, st) in segs.iter() {
        let vs = &st.visits[visit];
        k.sconv_x(p, at(&sc.route, row0 * TOPK * H * 2), at(&vs.conv, CONV_OFF[3]), l.mlp_conv, Some(at(&sc.res, row0 * H * 2)), at(&sc.x, row0 * H * 2),
                  at(&vs.snap, CONV_OFF[3]), H, *r, sq5, CONV_LEN / 4, Some((at(&sc.wts, row0 * TOPK * 4), TOPK)))?;
    }
    p.barrier();
    for (_, r, st) in segs.iter_mut() {
        let vs = &mut st.visits[visit];
        k.copy8(p, at(&vs.snap, (*r - 1) * CONV_LEN + CONV_OFF[3]), at(&vs.conv, CONV_OFF[3]), 3 * H * 4)?;
        vs.len += *r;
    }
    p.barrier();
    p.set_auto_barrier(true);
    Ok(())
}
