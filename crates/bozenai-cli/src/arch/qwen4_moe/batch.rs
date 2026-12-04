//! Multi-sequence speculative decoding (`serve --concurrency N`): one GPU pass verifies R = depth + 1 rows of each of B active
//! sequences (T = B * R rows). Weight-streaming stages (HC mixes, GDN / attention projections, MoE, final mixer, lm_head, MTP
//! head) run once over all T rows; the stateful stages (GDN conv + recurrence + commit, attention over each sequence's own KV
//! cache, PLE conv, accept / rollback, MTP attention) run per sequence on that sequence's state, side by side in the same levels.
//! Everything is encoded with the `qwen4_moe_b` kernel set (`Kernels::new_batch`), never with the single-user pipelines.
use super::attn::{AttnWeights, KvCache, IDX_BUDGET_BLOCKS, HD, NKV, NQ};
use super::gdn::{linear, GdnWeights, CONV_DIM, DK, HK, HV, VAL_DIM};
use super::hc::{inject, Pending, H, HC};
use super::model::{Mixer, Model, Pend, Scratch, SeqState, LAYERS, PLE_LAYER, VOCAB};
use super::mtp::Mtp;
use super::ple::PleGpu;
use super::spec::{SpecCtrl, RING};
use kernels::qwen4_moe::Kernels;
use kernels::{Pass, View};
use metal_rt::{Buffer, Device};

pub const MAX_B: usize = 8;
pub const MAX_R: usize = 4;
pub const MAX_T: usize = MAX_B * MAX_R;
/// draft / target top-k candidate rows are [row][64]
const KC: usize = 64;

fn v(b: &Buffer) -> View<'_> { View::new(b) }
/// Dev ablation: `BATCH_SKIP=moe,hc,gdn,attn,lm,mtp,rollback` drops stages from batched rounds (garbage output, timing only).
/// Batched rows up to this use the fused HC matvec kernels; above it the GEMM path (measured slower from 12 rows on for Qwen4-35B-A3B: default 8).
fn hc_fused_max() -> usize { static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new(); *V.get_or_init(|| std::env::var("BATCH_HC_FUSED_MAX").ok().and_then(|v| v.parse().ok()).unwrap_or(8)) }
fn skip(stage: &str) -> bool {
    static S: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    S.get_or_init(|| std::env::var("BATCH_SKIP").unwrap_or_default()).split(',').any(|x| x == stage)
}
fn at(b: &Buffer, off: usize) -> View<'_> { View { buf: b, offset: off } }

/// Per-sequence state of one concurrency slot.
pub struct Slot {
    pub seq: SeqState,
    /// the MTP head's KV cache for this sequence
    pub mkv: KvCache,
    pub sp: SpecCtrl,
    /// target sampling (temperature, top_p, top_k, seed); None = greedy
    pub sample: Option<(f32, f32, u32, u32)>,
    /// draft sampling for the MTP head; None = greedy drafts
    pub dsample: Option<(f32, f32, u32, u32)>,
    pub qdraft: bool,
    /// grid bound of this sequence's block scores (complete blocks upper bound) for the round being encoded
    pub nb_max: usize,
    /// M-RoPE table of an image prompt (t/h/w positions, [len, delta]); None = text (the batch set's null table)
    pub rope: Option<(Buffer, Buffer)>,
}
impl Slot {
    pub fn new(dev: &Device, cap: usize) -> Result<Self, String> {
        Ok(Self { seq: SeqState::new(dev, cap)?, mkv: KvCache::new(dev, cap)?, sp: SpecCtrl::new(dev)?, sample: None, dsample: None, qdraft: false, nb_max: 0, rope: None })
    }
}

/// Shared scratch of a batched round (T <= MAX_T rows).
pub struct BatchScratch {
    pub sc: Scratch,
    pub logits: Buffer, pub token: Buffer, pub cidx: Buffer, pub cval: Buffer, pub part: Buffer,
    // MTP head
    pub msc: Scratch, pub e: Buffer, pub en: Buffer, pub pe: Buffer, pub hn: Buffer, pub ph: Buffer,
    pub dlogits: Buffer, pub dcidx: Buffer, pub dcval: Buffer, pub dqid: Buffer, pub dqp: Buffer, pub mpart: Buffer,
    pub chain: Buffer,
}
impl BatchScratch {
    pub fn new(dev: &Device, draft_n: usize) -> Result<Self, String> {
        let t = MAX_T;
        let tp = MAX_T.div_ceil(super::gdn::PAD) * super::gdn::PAD;   // GEMM tiles read whole padded row blocks
        let part = t * NQ * 16 * 258 * 4 + 64;   // [row][16 heads][<=16 splits][256 + m, l] fp32
        Ok(Self { sc: Scratch::new(dev, t)?, logits: dev.alloc(t * VOCAB * 2)?, token: dev.alloc(t * 4 + 64)?, cidx: dev.alloc(t * KC * 4)?, cval: dev.alloc(t * KC * 4)?,
                  part: dev.alloc(part)?, msc: Scratch::new(dev, t)?, e: dev.alloc(tp * H * 2)?, en: dev.alloc(tp * H * 2)?, pe: dev.alloc(tp * H * 2)?,
                  hn: dev.alloc(tp * HC * H * 2)?, ph: dev.alloc(tp * HC * H * 2)?, dlogits: dev.alloc(t * draft_n.max(VOCAB) * 2)?, dcidx: dev.alloc(t * KC * 4)?,
                  dcval: dev.alloc(t * KC * 4)?, dqid: dev.alloc(t * KC * 4)?, dqp: dev.alloc(t * KC * 4)?, mpart: dev.alloc(part)?, chain: dev.alloc(MAX_B * HC * H * 2)? })
    }
}

/// Per-row byte strides of the scratch tensors that the per-sequence stages slice.
const QPROJ_ROW: usize = NQ * 2 * HD * 2;
const KVPROJ_ROW: usize = NKV * HD * 2;
const Q_ROW: usize = NQ * HD * 2;
const IDXQK_ROW: usize = 640 * 2;
const IDXQ_ROW: usize = 4 * 128 * 2;
const PART_ROW: usize = NQ * 16 * 258 * 4;

/// Attention of one decoder (or MTP) layer over the batch. `caches[b]`, `ctrls[b]`, `nbm[b]` belong to sequence b (rows b*r..).
#[allow(clippy::too_many_arguments)]
fn attn_b(w: &AttnWeights, k: &mut Kernels, p: &Pass, r: usize, x: View, sc: &Scratch, caches: &[&KvCache], ctrls: &[&Buffer], nbm: &[usize], part: &Buffer, out: View,
          ropes: &[&Option<(Buffer, Buffer)>]) -> Result<(), String> {
    let b = caches.len();
    let t = b * r;
    let a = &sc.attn;
    p.concurrent("attn");
    linear(k, p, &w.q, t, x, v(&a.qproj))?;
    linear(k, p, &w.k, t, x, v(&a.kproj))?;
    linear(k, p, &w.v, t, x, v(&a.vproj))?;
    linear(k, p, &w.idx.qk, t, x, v(&a.idx_qk))?;
    p.barrier();
    for s in 0..b {
        let c = caches[s]; let row = s * r;
        k.set_rope(ropes[s].clone());   // this sequence's rotary positions (image prompts: M-RoPE table)
        k.attn_prep_ex(p, r, c.cap, 0, at(&a.qproj, row * QPROJ_ROW), at(&a.kproj, row * KVPROJ_ROW), at(&a.vproj, row * KVPROJ_ROW), w.q_norm, w.k_norm,
                       at(&a.q, row * Q_ROW), v(&c.k), v(&c.v), Some(v(ctrls[s])))?;
        k.idx_prep_ex(p, r, 0, at(&a.idx_qk, row * IDXQK_ROW), w.idx.q_ln, at(&a.idx_q, row * IDXQ_ROW), v(&c.idx.raw), Some(v(ctrls[s])))?;
    }
    p.barrier();
    for s in 0..b { k.set_rope(ropes[s].clone()); k.idx_pool_ctrl(p, r, v(&caches[s].idx.raw), w.idx.k_ln, v(&caches[s].idx.pooled), v(ctrls[s]))?; }
    k.set_rope(None);
    p.barrier();
    let dense: Vec<bool> = nbm.iter().map(|&n| n <= IDX_BUDGET_BLOCKS).collect();
    if dense.iter().any(|d| !d) {
        for s in 0..b { if dense[s] { continue; }
            for i in 0..r { k.idx_scores_ex(p, nbm[s], at(&a.idx_q, (s * r + i) * IDXQ_ROW), v(&caches[s].idx.pooled), v(&caches[s].idx.scores[i]), Some(v(ctrls[s])), i as u32)?; } }
        p.barrier();
        for s in 0..b { if dense[s] { continue; } let c = caches[s];
            for i in 0..r { k.idx_topk_ex(p, nbm[s], 0, v(&c.idx.scores[i]), at(&c.idx.toks_all, i * c.idx.ts * 4), at(&c.idx.ntoks_all, i * 4), Some(v(ctrls[s])), i as u32)?; } }
        p.barrier();
    }
    let mut sp = 1;
    for s in 0..b {
        let c = caches[s]; let row = s * r;
        sp = k.attn_sparse_ctrl_partial(p, r, c.cap, c.idx.ts, at(&a.q, row * Q_ROW), v(&c.k), v(&c.v), v(&c.idx.toks_all), v(&c.idx.ntoks_all),
                                        at(&a.attn, row * Q_ROW), v(ctrls[s]), at(part, row * PART_ROW), dense[s])?;
    }
    p.barrier();
    if sp > 1 {
        for s in 0..b { let row = s * r; k.attn_sparse_combine_rows(p, r, at(part, row * PART_ROW), at(&a.attn, row * Q_ROW))?; }
        p.barrier();
    }
    k.attn_gate(p, t, v(&a.attn), v(&a.qproj), v(&a.gated))?;
    p.barrier();
    linear(k, p, &w.o, t, v(&a.gated), out)?;
    p.barrier();
    p.set_auto_barrier(true);
    Ok(())
}

/// GDN layer `gi` over the batch (verification rows: per-row snapshots + deferred commit).
#[allow(clippy::too_many_arguments)]
fn gdn_b(w: &GdnWeights, k: &mut Kernels, p: &Pass, r: usize, x: View, sc: &Scratch, slots: &mut [&mut Slot], gi: usize, out: View) -> Result<(), String> {
    let b = slots.len();
    let t = b * r;
    let g = &sc.gdn;
    p.concurrent("gdn");
    linear(k, p, &w.qkv, t, x, v(&g.mixed))?;
    linear(k, p, &w.z, t, x, v(&g.z))?;
    linear(k, p, &w.b, t, x, v(&g.b))?;
    linear(k, p, &w.a, t, x, v(&g.a))?;
    p.barrier();
    k.gdn_gates(p, t, HV, v(&g.a), v(&g.b), w.a_log, w.dt_bias, v(&g.g), v(&g.beta))?;
    for (s, sl) in slots.iter_mut().enumerate() {
        let st = &mut sl.seq.gdn[gi]; let row = s * r;
        let (cin, cout) = (st.cur, 1 - st.cur);
        k.gdn_conv_norm(p, r, CONV_DIM, HK, (DK as f32).powf(-0.5), at(&g.mixed, row * CONV_DIM * 2), v(&st.conv[cin]), w.conv_w, at(&g.conv_out, row * CONV_DIM * 2),
                        v(&st.conv[cout]), Some(v(&st.conv_mid)), st.nmid, at(&g.qkn, row * 2 * HK * DK * 2))?;
        st.cur = cout;
    }
    p.barrier();
    for (s, sl) in slots.iter().enumerate() {
        let st = &sl.seq.gdn[gi]; let row = s * r;
        k.gdn_recurrent_verify(p, r, CONV_DIM, HK, HV, at(&g.qkn, row * 2 * HK * DK * 2), at(&g.conv_out, row * CONV_DIM * 2), at(&g.g, row * HV * 4), at(&g.beta, row * HV * 4),
                               v(&st.rec), at(&g.y, row * VAL_DIM * 2), v(&st.st_qkn), v(&st.st_conv), v(&st.st_g), v(&st.st_beta))?;
    }
    p.barrier();
    k.gdn_norm_gate(p, t, HV, 1e-6, v(&g.y), v(&g.z), w.norm_w, v(&g.normed))?;
    p.barrier();
    linear(k, p, &w.out, t, v(&g.normed), out)?;
    p.barrier();
    p.set_auto_barrier(true);
    Ok(())
}

impl Model<'_> {
    /// PLE block over the batch: projections on all rows, the causal conv per sequence.
    fn ple_b(&self, k: &mut Kernels, p: &Pass, r: usize, sc: &Scratch, slots: &mut [&mut Slot]) -> Result<(), String> {
        let b = slots.len(); let t = b * r;
        let (w, ps) = (&self.ple, &sc.ple);
        let hid = v(&sc.hidden);
        linear(k, p, &w.key_proj, t, v(&ps.emb), v(&ps.keys_raw))?;
        k.rmsnorm(p, t, HC * H, H, 1e-6, v(&ps.keys_raw), w.norm_key, v(&ps.keys))?;
        linear(k, p, &w.value_proj, t, v(&ps.emb), v(&ps.values))?;
        k.rmsnorm(p, t, HC * H, H, 1e-6, hid, w.norm_query, v(&ps.queries))?;
        k.ple_gated(p, t, H, HC, v(&ps.keys), v(&ps.queries), v(&ps.values), v(&ps.gated))?;
        k.rmsnorm(p, t, HC * H, H, 1e-6, v(&ps.gated), w.norm_conv, v(&ps.normed))?;
        p.concurrent("ple_conv");
        let row_b = HC * H * 2;
        for (s, sl) in slots.iter_mut().enumerate() {
            let st = &mut sl.seq.ple; let row = s * r;
            let (cin, cout) = (st.cur, 1 - st.cur);
            k.ple_conv(p, r, HC * H, at(&ps.normed, row * row_b), v(&st.conv[cin]), w.conv_w, at(&ps.gated, row * row_b), at(&ps.delta, row * row_b), v(&st.conv[cout]), Some(v(&st.conv_mid)), st.nmid)?;
            st.cur = cout;
        }
        p.barrier();
        p.set_auto_barrier(true);
        Ok(())
    }

    /// One decoder layer over the batch (`layer_ex` with the per-sequence stages split out).
    #[allow(clippy::too_many_arguments)]
    fn layer_b(&self, k: &mut Kernels, p: &Pass, li: usize, r: usize, bs: &BatchScratch, slots: &mut [&mut Slot], pend_in: Pend, defer_out: bool) -> Result<Pend, String> {
        let sc = &bs.sc;
        let t = slots.len() * r;
        let (hid, mixed, injw, branch) = (v(&sc.hidden), v(&sc.mixed), v(&sc.injw), v(&sc.branch));
        let l = &self.layers[li];
        let mut pend = pend_in;
        if li == PLE_LAYER {
            if pend != Pend::None { assert!(pend == Pend::Branch); inject(k, p, t, branch, hid, injw, hid)?; pend = Pend::None; }
            self.ple_b(k, p, r, sc, slots)?;
            k.add_bf16(p, t * HC * H, hid, v(&sc.ple.delta))?;
        }
        let hcf = t <= hc_fused_max();
        if !skip("hc") { match pend {
            Pend::None => l.attn_hc.mix_with(k, p, t, hid, &sc.hc, mixed, Some(injw), hcf)?,
            Pend::Branch => l.attn_hc.mix_pending_src_f(k, p, t, hid, Pending::Branch(branch), injw, &sc.hc, mixed, Some(injw), hcf)?,
            Pend::Moe => l.attn_hc.mix_pending_src_f(k, p, t, hid, Pending::Moe { down: v(&sc.moe.down), scores: v(&sc.moe.scores), shared: v(&sc.moe.shared), sgate: v(&sc.moe.sgate) }, injw, &sc.hc, mixed, Some(injw), true)?,
        } }
        match &l.mixer {
            Mixer::Gdn(_) if skip("gdn") => {}
            Mixer::Attn(_) if skip("attn") => {}
            Mixer::Gdn(w) => gdn_b(w, k, p, r, mixed, sc, slots, li - li / 4, branch)?,
            Mixer::Attn(w) => {
                let caches: Vec<&KvCache> = slots.iter().map(|s| &s.seq.kv[li / 4]).collect();
                let ctrls: Vec<&Buffer> = slots.iter().map(|s| &s.sp.ctrl).collect();
                let nbm: Vec<usize> = slots.iter().map(|s| s.nb_max).collect();
                let ropes: Vec<&Option<(Buffer, Buffer)>> = slots.iter().map(|s| &s.rope).collect();
                attn_b(w, k, p, r, mixed, sc, &caches, &ctrls, &nbm, &bs.part, branch, &ropes)?
            }
        }
        if !skip("hc") { l.mlp_hc.mix_pending_src_f(k, p, t, hid, Pending::Branch(branch), injw, &sc.hc, mixed, Some(injw), hcf)?; }
        if skip("moe") { return Ok(if defer_out { Pend::Branch } else { Pend::None }); }
        // the deferred (un-combined) MoE can only be consumed by the fused HC norm
        let next_hcf = li + 1 >= LAYERS || hcf;
        if defer_out && li + 1 != PLE_LAYER && next_hcf {
            l.moe.forward_path(k, p, t, mixed, &sc.moe, mixed, false, true, true)?;
            return Ok(Pend::Moe);
        }
        l.moe.forward_path(k, p, t, mixed, &sc.moe, branch, false, true, false)?;
        if defer_out { Ok(Pend::Branch) } else { inject(k, p, t, branch, hid, injw, hid)?; Ok(Pend::None) }
    }

    /// Encode one batched speculative round (verify, decide, roll back, draft) for every slot into `p`.
    #[allow(clippy::too_many_arguments)]
    pub fn batch_round(&self, k: &mut Kernels, p: &Pass, bs: &BatchScratch, mtp: &Mtp, gpu: &PleGpu, slots: &mut [&mut Slot], depth: usize) -> Result<(), String> {
        let r = depth + 1;
        let b = slots.len();
        assert!(b >= 1 && b <= MAX_B && r <= MAX_R);
        let t = b * r;
        let sc = &bs.sc;
        for sl in slots.iter_mut() {
            sl.seq.set_save_mid_n(true, depth);
            for g in &mut sl.seq.gdn { g.defer = true; }
        }
        // inputs: ids, PLE rows (chained context per row), embeddings
        p.concurrent("inputs");
        for sl in slots.iter() { k.specn_prep(p, v(&sl.sp.state), v(&sl.sp.ids), r)?; }
        p.barrier();
        for i in 0..r {   // row i's PLE context input is row i-1's output: one level per row, all sequences side by side
            for (s, sl) in slots.iter().enumerate() {
                let cin = if i == 0 { v(&sl.sp.ctx) } else { at(&sl.sp.ctxs, (i - 1) * 16) };
                k.ple_decode_ex(p, v(&sl.sp.ids), v(&gpu.tab), v(&gpu.shard_ptrs), cin, at(&sl.sp.ctxs, i * 16), v(&sc.ple.emb), ((s * r + i) * H) as u32, i as u32, &gpu.keep)?;
            }
            p.barrier();
        }
        for (s, sl) in slots.iter().enumerate() { k.embed_tile(p, r, H, HC, &self.embed, v(&sl.sp.ids), at(&sc.hidden, s * r * HC * H * 2))?; }
        p.barrier();
        p.set_auto_barrier(true);
        // trunk
        let mut pend = Pend::None;
        for li in 0..LAYERS { pend = self.layer_b(k, p, li, r, bs, slots, pend, true)?; }
        let hcf = t <= hc_fused_max();
        match pend {
            Pend::Moe => self.final_mixer.mix_pending_src_f(k, p, t, v(&sc.hidden), Pending::Moe { down: v(&sc.moe.down), scores: v(&sc.moe.scores), shared: v(&sc.moe.shared), sgate: v(&sc.moe.sgate) }, v(&sc.injw), &sc.hc, v(&sc.mixed), None, true)?,
            Pend::Branch => self.final_mixer.mix_pending_src_f(k, p, t, v(&sc.hidden), Pending::Branch(v(&sc.branch)), v(&sc.injw), &sc.hc, v(&sc.mixed), None, hcf)?,
            Pend::None => self.final_mixer.mix_with(k, p, t, v(&sc.hidden), &sc.hc, v(&sc.mixed), None, hcf)?,
        }
        if !skip("lm") { if std::env::var("BATCH_LM_GEMM").is_ok() { linear(k, p, &self.lm_head, t, v(&sc.mixed), v(&bs.logits))?; } else { k.qmv(p, &self.lm_head, t, v(&sc.mixed), v(&bs.logits))?; } }
        // decide per sequence
        p.concurrent("decide");
        for (s, sl) in slots.iter().enumerate() {
            let row = s * r;
            if let Some((_, _, top_k, _)) = sl.sample { k.logits_topk(p, r, VOCAB, top_k as usize, at(&bs.logits, row * VOCAB * 2), at(&bs.cidx, row * KC * 4), at(&bs.cval, row * KC * 4))?; }
            else { for i in 0..r { k.argmax_bf16(p, VOCAB, at(&bs.logits, (row + i) * VOCAB * 2), at(&bs.token, (row + i) * 4))?; } }
        }
        p.barrier();
        for (s, sl) in slots.iter().enumerate() {
            let row = s * r; let sp = &sl.sp;
            if let Some((temp, top_p, top_k, seed)) = sl.sample {
                if sl.qdraft { k.specn_decide_sampleq(p, at(&bs.cidx, row * KC * 4), at(&bs.cval, row * KC * 4), v(&sp.state), v(&sp.ctrl), v(&sp.ring), v(&sp.mtp_ids), RING as u32, r, top_k as usize, temp, top_p, seed, v(&sp.sid), v(&sp.sq))?; }
                else { k.specn_decide_sample(p, at(&bs.cidx, row * KC * 4), at(&bs.cval, row * KC * 4), v(&sp.state), v(&sp.ctrl), v(&sp.ring), v(&sp.mtp_ids), RING as u32, r, top_k as usize, temp, top_p, seed)?; }
            } else { k.specn_decide(p, at(&bs.token, row * 4), v(&sp.state), v(&sp.ctrl), v(&sp.ring), v(&sp.mtp_ids), RING as u32, r)?; }
        }
        p.barrier();
        // roll back / commit the stateful layers of every sequence (all independent)
        for sl in slots.iter().filter(|_| !skip("rollback")) {
            let ctrl = v(&sl.sp.ctrl);
            for g in &sl.seq.gdn {
                k.gdn_commit(p, CONV_DIM, HK, HV, v(&g.st_qkn), v(&g.st_conv), v(&g.st_g), v(&g.st_beta), v(&g.rec), ctrl)?;
                k.copy_u32_sel(p, 3 * 8192 / 2, 3 * 8192 / 2, depth, v(&g.conv_mid), v(&g.conv[g.cur]), ctrl)?;
            }
            k.copy_u32_sel(p, 9 * 8192 / 2, 9 * 8192 / 2, depth, v(&sl.seq.ple.conv_mid), v(&sl.seq.ple.conv[sl.seq.ple.cur]), ctrl)?;
            k.ple_ctx_selectn(p, v(&sl.sp.ctxs), v(&sl.sp.ctx), ctrl)?;
        }
        p.barrier();
        p.set_auto_barrier(true);
        // MTP head over all verified rows, then the chained single-row drafts
        let ids: Vec<&Buffer> = slots.iter().map(|s| &s.sp.mtp_ids).collect();
        let ctrls: Vec<&Buffer> = slots.iter().map(|s| &s.sp.ctrl).collect();
        let nbm: Vec<usize> = slots.iter().map(|s| s.nb_max).collect();
        let mkv: Vec<&KvCache> = slots.iter().map(|s| &s.mkv).collect();
        let outs: Vec<&Buffer> = slots.iter().map(|s| &s.sp.mtp_tok).collect();
        if !skip("mtp") { self.mtp_b(mtp, k, p, r, v(&sc.hidden), &ids, &mkv, &ctrls, &nbm, bs, slots, 100, &outs, true, 1)?; }
        p.concurrent("pick");
        for (s, sl) in slots.iter().enumerate() {
            k.specn_pick_hidden(p, at(&bs.msc.hidden, s * r * HC * H * 2), at(&bs.chain, s * HC * H * 2), v(&sl.sp.ctrl))?;
            k.specn_finish(p, v(&sl.sp.mtp_tok), v(&sl.sp.state), v(&sl.sp.ctrl))?;
        }
        p.barrier();
        p.set_auto_barrier(true);
        for j in (1..depth).filter(|_| !skip("mtp")) {
            p.concurrent("chain_in");
            for sl in slots.iter() { k.specn_chain_in(p, v(&sl.sp.state), v(&sl.sp.ids1), v(&sl.sp.ctrl), v(&sl.sp.ctrl2), j as u32, (j - 1) as u32)?; }
            p.barrier();
            p.set_auto_barrier(true);
            let ids1: Vec<&Buffer> = slots.iter().map(|s| &s.sp.ids1).collect();
            let ctrl2: Vec<&Buffer> = slots.iter().map(|s| &s.sp.ctrl2).collect();
            let nbm2: Vec<usize> = slots.iter().map(|s| s.nb_max + depth).collect();
            let hin = if j == 1 { v(&bs.chain) } else { v(&bs.msc.hidden) };
            let outs: Vec<&Buffer> = slots.iter().map(|s| &s.sp.tok1).collect();
            self.mtp_b(mtp, k, p, 1, hin, &ids1, &mkv, &ctrl2, &nbm2, bs, slots, 110 + j as u32, &outs, false, (j + 1) as u32)?;
            p.concurrent("chain_out");
            for sl in slots.iter() { k.specn_chain_out(p, v(&sl.sp.tok1), v(&sl.sp.state), (j + 1) as u32)?; }
            p.barrier();
            p.set_auto_barrier(true);
        }
        for sl in slots.iter() { if sl.qdraft { for slot in depth + 1..=3 { k.q_onehot(p, v(&sl.sp.state), v(&sl.sp.sid), v(&sl.sp.sq), slot as u32)?; } } }
        Ok(())
    }

    /// MTP head over `r` rows per sequence (`forward_spec_n` with per-sequence attention). Draft tokens go to `out(slot)`;
    /// sampled drafts also store their q distribution into the slot's (sid, sq) at depth slot `qslot` (row chosen by ctrl when `use_a`).
    #[allow(clippy::too_many_arguments)]
    fn mtp_b(&self, mtp: &Mtp, k: &mut Kernels, p: &Pass, r: usize, hidden: View, ids: &[&Buffer], mkv: &[&KvCache], ctrls: &[&Buffer], nbm: &[usize],
             bs: &BatchScratch, slots: &[&mut Slot], salt: u32, outs: &[&Buffer], use_a: bool, qslot: u32) -> Result<(), String> {
        let b = slots.len(); let t = b * r;
        let ms = &bs.msc;
        for s in 0..b { k.embed_tile(p, r, H, 1, &self.embed, v(ids[s]), at(&bs.e, s * r * H * 2))?; }
        k.rmsnorm(p, t, H, H, 1e-6, v(&bs.e), mtp.norm_e, v(&bs.en))?;
        linear(k, p, &mtp.fc_e, t, v(&bs.en), v(&bs.pe))?;
        k.rmsnorm(p, t, HC * H, HC * H, 1e-6, hidden, mtp.norm_h, v(&bs.hn))?;
        linear(k, p, &mtp.fc_h, t * HC, v(&bs.hn), v(&bs.ph))?;
        k.mtp_fuse(p, t, v(&bs.pe), v(&bs.ph), v(&ms.hidden))?;
        let (hid, mixed, injw, branch) = (v(&ms.hidden), v(&ms.mixed), v(&ms.injw), v(&ms.branch));
        let hcf = t <= hc_fused_max();
        mtp.attn_hc.mix_with(k, p, t, hid, &ms.hc, mixed, Some(injw), hcf)?;
        let ropes: Vec<&Option<(Buffer, Buffer)>> = slots.iter().map(|s| &s.rope).collect();
        attn_b(&mtp.attn, k, p, r, mixed, ms, mkv, ctrls, nbm, &bs.mpart, branch, &ropes)?;
        mtp.mlp_hc.mix_pending_src_f(k, p, t, hid, Pending::Branch(branch), injw, &ms.hc, mixed, Some(injw), hcf)?;
        mtp.moe.forward_path(k, p, t, mixed, &ms.moe, branch, false, true, false)?;
        inject(k, p, t, branch, hid, injw, hid)?;
        mtp.mixer.mix_with(k, p, t, hid, &ms.hc, mixed, None, hcf)?;
        let d = mtp.draft.as_ref().ok_or("--concurrency needs the MTP draft head (BOZEN_DRAFT_VOCAB != 0)")?;
        k.qmv(p, &d.qw(), t, mixed, v(&bs.dlogits))?;
        p.concurrent("mtp_pick");
        for (s, sl) in slots.iter().enumerate() {
            if let Some((_, _, dk, _)) = sl.dsample { k.logits_topk(p, r, d.n, dk as usize, at(&bs.dlogits, s * r * d.n * 2), at(&bs.dcidx, s * r * KC * 4), at(&bs.dcval, s * r * KC * 4))?; }
        }
        p.barrier();
        for (s, sl) in slots.iter().enumerate() {
            let row = s * r;
            let o = outs[s];
            if let Some((dt, dp, dk, seed)) = sl.dsample {
                k.draft_pick(p, r, dk as usize, dt, dp, seed, salt, at(&bs.dcidx, row * KC * 4), at(&bs.dcval, row * KC * 4), v(&d.map), v(o), at(&bs.dqid, row * KC * 4), at(&bs.dqp, row * KC * 4), v(ctrls[s]))?;
            } else {
                for i in 0..r { k.argmax_map(p, d.n, at(&bs.dlogits, (row + i) * d.n * 2), v(&d.map), at(o, i * 4))?; }
            }
        }
        p.barrier();
        for (s, sl) in slots.iter().enumerate() {
            if sl.qdraft { k.q_copy(p, at(&bs.dqid, s * r * KC * 4), at(&bs.dqp, s * r * KC * 4), v(&sl.sp.sid), v(&sl.sp.sq), v(&sl.sp.ctrl), use_a, 0, qslot)?; }
        }
        p.barrier();
        p.set_auto_barrier(true);
        Ok(())
    }
}
