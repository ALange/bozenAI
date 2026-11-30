//! GPU-resident speculative decoding rounds (MTP draft + 2-row verification, accept/rollback decided on the GPU).
use super::model::{Model, Pend, Scratch, SeqState, VOCAB};
use super::mtp::{Mtp, MtpState};
use super::ple::PleGpu;
use super::hc::{H, HC};
use kernels::qwen4_exp::Kernels;
use kernels::{Pending, View};
use metal_rt::{Buffer, Device};

pub const RING: usize = 8;

/// Small shared buffers that carry the speculative state between rounds (all read/written by GPU kernels).
pub struct SpecCtrl {
    pub ctrl: Buffer,     // [0] committed position, [1] last accept flag, [2] round counter
    pub state: Buffer,    // [0] cur token, [1] draft token, [2] next cur
    pub ids: Buffer,      // 2 verify input tokens
    pub ring: Buffer,     // RING x {n2, n3, accept, round}
    pub mtp_ids: Buffer,  // [n2, n3]
    pub mtp_tok: Buffer,  // MTP guesses for both rows
    pub ctx: Buffer, pub ctx_mid: Buffer, pub ctx_full: Buffer,   // PLE token context (2 x i64)
    pub ctxs: Buffer,     // PLE context after each verify row (up to 4 x 2 x i64)
    pub ids1: Buffer, pub ctrl2: Buffer, pub chain_hid: Buffer, pub tok1: Buffer,   // chained-draft scratch
    /// speculative sampling: (temperature, top_p, top_k, seed); None = greedy
    pub sample: std::cell::Cell<Option<(f32, f32, u32, u32)>>, pub cidx: Buffer, pub cval: Buffer,
    /// sampled drafts: q distribution of the pending draft at each depth slot ([4][64] ids / probs)
    pub qdraft: std::cell::Cell<bool>, pub sid: Buffer, pub sq: Buffer,
}
impl SpecCtrl {
    pub fn new(dev: &Device) -> Result<Self, String> {
        Ok(Self { ctrl: dev.alloc(64)?, state: dev.alloc(64)?, ids: dev.alloc(64)?, ring: dev.alloc(RING * 32 + 64)?, mtp_ids: dev.alloc(64)?, mtp_tok: dev.alloc(64)?,
                  ctx: dev.alloc(16)?, ctx_mid: dev.alloc(16)?, ctx_full: dev.alloc(16)?,
                  ctxs: dev.alloc(64)?, ids1: dev.alloc(16)?, ctrl2: dev.alloc(64)?, chain_hid: dev.alloc(10240 * 2)?, tok1: dev.alloc(16)?,
                  sample: std::cell::Cell::new(None), cidx: dev.alloc(4 * 64 * 4)?, cval: dev.alloc(4 * 64 * 4)?,
                  qdraft: std::cell::Cell::new(false), sid: dev.alloc(4 * 64 * 4)?, sq: dev.alloc(4 * 64 * 4)? })
    }
    fn u32s(b: &Buffer) -> *mut u32 { metal_rt::contents_ptr(b) as *mut u32 }
    /// Initialize after prefill: committed position, first token (bonus), first draft, PLE context.
    pub fn init(&self, pos: usize, cur: u32, draft: u32, ple_ctx: [i64; 2]) {
        unsafe {
            let c = Self::u32s(&self.ctrl); *c = pos as u32; *c.add(1) = 1; *c.add(2) = 0;
            let s = Self::u32s(&self.state); *s = cur; *s.add(1) = draft; *s.add(2) = cur;
            let x = metal_rt::contents_ptr(&self.ctx) as *mut i64; *x = ple_ctx[0]; *x.add(1) = ple_ctx[1];
        }
    }
    /// Initialize the generalized (R-row) loop: committed position, cur token, drafts d1..d3, PLE context.
    pub fn init_n(&self, pos: usize, cur: u32, drafts: &[u32], ple_ctx: [i64; 2]) {
        unsafe {
            let c = Self::u32s(&self.ctrl); *c = pos as u32; *c.add(1) = 0; *c.add(2) = 0;
            let s = Self::u32s(&self.state); *s = cur; for (i, d) in drafts.iter().enumerate() { *s.add(1 + i) = *d; }
            let x = metal_rt::contents_ptr(&self.ctx) as *mut i64; *x = ple_ctx[0]; *x.add(1) = ple_ctx[1];
        }
    }
    pub fn init_q_onehot(&self, drafts: &[u32]) {
        unsafe {
            let (id, pr) = (Self::u32s(&self.sid), metal_rt::contents_ptr(&self.sq) as *mut f32);
            for slot in 0..4 { for j in 0..64 { *id.add(slot * 64 + j) = u32::MAX; *pr.add(slot * 64 + j) = 0.0; } }
            for (i, d) in drafts.iter().enumerate() { *id.add((1 + i) * 64) = *d; *pr.add((1 + i) * 64) = 1.0; }
        }
    }
    /// Ring entry of round `r` for the generalized loop: (accepted drafts, verified tokens n_0..n_a).
    pub fn entry_n(&self, r: usize, rows: usize) -> (usize, Vec<u32>) {
        unsafe { let e = Self::u32s(&self.ring).add((r % RING) * 8); let a = *e as usize; (a, (0..=a.min(rows - 1)).map(|i| *e.add(2 + i)).collect()) }
    }
    /// Ring entry of round `r`: (n2, n3, accept).
    pub fn entry(&self, r: usize) -> (u32, u32, bool) {
        unsafe { let e = Self::u32s(&self.ring).add((r % RING) * 4); (*e, *e.add(1), *e.add(2) != 0) }
    }
}

fn v(b: &Buffer) -> View<'_> { View::new(b) }

impl Model<'_> {
    /// Encode one full speculative round into a single command buffer (no CPU decisions): verify [cur, draft], decide, roll back the
    /// stateful layers if the draft was rejected, run the MTP head for the next draft, advance the control state.
    #[allow(clippy::too_many_arguments)]
    pub fn spec_round(&self, k: &mut Kernels, sc: &Scratch, st: &mut SeqState, mtp: &Mtp, ms: &MtpState, gpu: &PleGpu, sp: &SpecCtrl, nb_max: usize) -> Result<Pending, String> {
        self.spec_rounds(k, sc, st, mtp, ms, gpu, sp, nb_max, 1)
    }

    /// `n` consecutive rounds in ONE command buffer (amortizes per-submission overhead).
    #[allow(clippy::too_many_arguments)]
    pub fn spec_rounds(&self, k: &mut Kernels, sc: &Scratch, st: &mut SeqState, mtp: &Mtp, ms: &MtpState, gpu: &PleGpu, sp: &SpecCtrl, nb_max: usize, n: usize) -> Result<Pending, String> {
        let p = k.begin()?;
        for i in 0..n { self.spec_round_into(k, &p, sc, st, mtp, ms, gpu, sp, nb_max + 2 * i)?; }
        Ok(p.commit())
    }

    #[allow(clippy::too_many_arguments)]
    fn spec_round_into(&self, k: &mut Kernels, p: &kernels::Pass, sc: &Scratch, st: &mut SeqState, mtp: &Mtp, ms: &MtpState, gpu: &PleGpu, sp: &SpecCtrl, nb_max: usize) -> Result<(), String> {
        let p = p;
        k.spec_prep(p, v(&sp.state), v(&sp.ids))?;
        // PLE rows for both tokens, chaining the context: ctx -> ctx_mid -> ctx_full
        k.ple_decode_ex(p, v(&sp.ids), v(&gpu.tab), v(&gpu.shard_ptrs), v(&sp.ctx), v(&sp.ctx_mid), v(&sc.ple.emb), 0, 0, &gpu.keep)?;
        k.ple_decode_ex(p, v(&sp.ids), v(&gpu.tab), v(&gpu.shard_ptrs), v(&sp.ctx_mid), v(&sp.ctx_full), v(&sc.ple.emb), 2560, 1, &gpu.keep)?;
        k.embed_tile(p, 2, H, HC, &self.embed, v(&sp.ids), v(&sc.hidden))?;
        let mut pend = Pend::None;
        for li in 0..super::model::LAYERS { pend = self.layer_ex(k, p, li, 2, sc, st, pend, true, Some((&sp.ctrl, nb_max)))?; }
        self.final_mix(k, p, 2, sc, pend)?;
        k.qmv(p, &self.lm_head, 2, v(&sc.mixed), v(&sc.logits))?;
        for r in 0..2 { k.argmax_bf16(p, VOCAB, View { buf: &sc.logits, offset: r * VOCAB * 2 }, View { buf: &sc.token, offset: r * 4 })?; }
        k.spec_decide(p, v(&sc.token), v(&sp.state), v(&sp.ctrl), v(&sp.ring), v(&sp.mtp_ids), RING as u32)?;
        // roll back the stateful layers when the draft was rejected (conditional on ctrl[1])
        for g in &st.gdn {
            k.copy_u32_if_reject(p, 128 * 128 * 48, v(&g.rec_mid), v(&g.rec), v(&sp.ctrl))?;
            k.copy_u32_if_reject(p, 3 * 10240 / 2, v(&g.conv_mid), v(&g.conv[g.cur]), v(&sp.ctrl))?;
        }
        k.copy_u32_if_reject(p, 9 * 10240 / 2, v(&st.ple.conv_mid), v(&st.ple.conv[st.ple.cur]), v(&sp.ctrl))?;
        k.ple_ctx_select(p, v(&sp.ctx_mid), v(&sp.ctx_full), v(&sp.ctx), v(&sp.ctrl))?;
        mtp.forward_spec(self, k, p, v(&sc.hidden), v(&sp.mtp_ids), ms, v(&sp.ctrl), nb_max, v(&sp.mtp_tok))?;
        k.spec_finish(p, v(&sp.mtp_tok), v(&sp.state), v(&sp.ctrl))?;
        Ok(())
    }

    /// Generalized round: verify R = 1 + depth rows [cur, d1..d_depth], accept the longest matching draft prefix on the GPU, roll the stateful
    /// layers back to the accepted row, run the MTP head over all R positions, then chain `depth - 1` single-row MTP steps for the next drafts.
    #[allow(clippy::too_many_arguments)]
    pub fn spec_rounds_n(&self, k: &mut Kernels, sc: &Scratch, st: &mut SeqState, mtp: &Mtp, ms: &MtpState, gpu: &PleGpu, sp: &SpecCtrl, nb_max: usize, depth: usize, n: usize) -> Result<Pending, String> {
        let p = k.begin()?;
        for i in 0..n { self.spec_round_n_into(k, &p, sc, st, mtp, ms, gpu, sp, nb_max + (depth + 1) * i, depth)?; }
        Ok(p.commit())
    }

    #[allow(clippy::too_many_arguments)]
    fn spec_round_n_into(&self, k: &mut Kernels, p: &kernels::Pass, sc: &Scratch, st: &mut SeqState, mtp: &Mtp, ms: &MtpState, gpu: &PleGpu, sp: &SpecCtrl, nb_max: usize, depth: usize) -> Result<(), String> {
        let r = depth + 1;
        st.set_save_mid_n(true, depth);
        let defer = std::env::var("BOZEN_GDN_DEFER").map(|x| x != "0").unwrap_or(true);
        for g in &mut st.gdn { g.defer = defer; }
        k.specn_prep(p, v(&sp.state), v(&sp.ids), r)?;
        for i in 0..r {
            let cin = if i == 0 { v(&sp.ctx) } else { View { buf: &sp.ctxs, offset: (i - 1) * 16 } };
            let cout = View { buf: &sp.ctxs, offset: i * 16 };
            k.ple_decode_ex(p, v(&sp.ids), v(&gpu.tab), v(&gpu.shard_ptrs), cin, cout, v(&sc.ple.emb), (i * 2560) as u32, i as u32, &gpu.keep)?;
        }
        k.embed_tile(p, r, H, HC, &self.embed, v(&sp.ids), v(&sc.hidden))?;
        let mut pend = Pend::None;
        for li in 0..super::model::LAYERS { pend = self.layer_ex(k, p, li, r, sc, st, pend, true, Some((&sp.ctrl, nb_max)))?; }
        self.final_mix(k, p, r, sc, pend)?;
        k.qmv(p, &self.lm_head, r, v(&sc.mixed), v(&sc.logits))?;
        if let Some((temp, top_p, top_k, seed)) = sp.sample.get() {
            k.logits_topk(p, r, VOCAB, top_k as usize, v(&sc.logits), v(&sp.cidx), v(&sp.cval))?;
            if sp.qdraft.get() { k.specn_decide_sampleq(p, v(&sp.cidx), v(&sp.cval), v(&sp.state), v(&sp.ctrl), v(&sp.ring), v(&sp.mtp_ids), RING as u32, r, top_k as usize, temp, top_p, seed, v(&sp.sid), v(&sp.sq))?; }
            else { k.specn_decide_sample(p, v(&sp.cidx), v(&sp.cval), v(&sp.state), v(&sp.ctrl), v(&sp.ring), v(&sp.mtp_ids), RING as u32, r, top_k as usize, temp, top_p, seed)?; }
        } else {
            for i in 0..r { k.argmax_bf16(p, VOCAB, View { buf: &sc.logits, offset: i * VOCAB * 2 }, View { buf: &sc.token, offset: i * 4 })?; }
            k.specn_decide(p, v(&sc.token), v(&sp.state), v(&sp.ctrl), v(&sp.ring), v(&sp.mtp_ids), RING as u32, r)?;
        }
        let skip = std::env::var("SPEC_SKIP").unwrap_or_default();
        if !skip.contains("rollback") { for g in &st.gdn {
            if defer { k.gdn_commit(p, super::gdn::CONV_DIM, super::gdn::HK, super::gdn::HV, v(&g.st_qkn), v(&g.st_conv), v(&g.st_g), v(&g.st_beta), v(&g.rec), v(&sp.ctrl))?; }
            else { k.copy_u32_sel(p, 128 * 128 * 48, 128 * 128 * 48, depth, v(&g.rec_mid), v(&g.rec), v(&sp.ctrl))?; }
            k.copy_u32_sel(p, 3 * 10240 / 2, 3 * 10240 / 2, depth, v(&g.conv_mid), v(&g.conv[g.cur]), v(&sp.ctrl))?;
        }
        k.copy_u32_sel(p, 9 * 10240 / 2, 9 * 10240 / 2, depth, v(&st.ple.conv_mid), v(&st.ple.conv[st.ple.cur]), v(&sp.ctrl))?; }
        k.ple_ctx_selectn(p, v(&sp.ctxs), v(&sp.ctx), v(&sp.ctrl))?;
        mtp.dsalt.set(100);
        if !skip.contains("mtp") { mtp.forward_spec_n(self, k, p, r, v(&sc.hidden), v(&sp.mtp_ids), ms, v(&sp.ctrl), nb_max, v(&sp.mtp_tok))?; }
        if sp.qdraft.get() { let d = mtp.draft.as_ref().unwrap(); k.q_copy(p, v(&d.qid), v(&d.qp), v(&sp.sid), v(&sp.sq), v(&sp.ctrl), true, 0, 1)?; }
        k.specn_pick_hidden(p, v(&ms.sc.hidden), v(&sp.chain_hid), v(&sp.ctrl))?;
        k.specn_finish(p, v(&sp.mtp_tok), v(&sp.state), v(&sp.ctrl))?;
        if !skip.contains("chain") { for j in 1..depth {   // chained drafts: d_{j+1} from (MTP hidden, d_j) at MTP position pos_new + j - 1
            k.specn_chain_in(p, v(&sp.state), v(&sp.ids1), v(&sp.ctrl), v(&sp.ctrl2), j as u32, (j - 1) as u32)?;
            let hin = if j == 1 { v(&sp.chain_hid) } else { v(&ms.sc.hidden) };
            mtp.dsalt.set(110 + j as u32);
            mtp.forward_spec_n(self, k, p, 1, hin, v(&sp.ids1), ms, v(&sp.ctrl2), nb_max + depth, v(&sp.tok1))?;
            if sp.qdraft.get() { let d = mtp.draft.as_ref().unwrap(); k.q_copy(p, v(&d.qid), v(&d.qp), v(&sp.sid), v(&sp.sq), v(&sp.ctrl), false, 0, (j + 1) as u32)?; }
            k.specn_chain_out(p, v(&sp.tok1), v(&sp.state), (j + 1) as u32)?;
        } }
        // drafts beyond this round's depth are stale (not drawn from q in the current context): give them a one-hot q
        if sp.qdraft.get() { for slot in depth + 1..=3 { k.q_onehot(p, v(&sp.state), v(&sp.sid), v(&sp.sq), slot as u32)?; } }
        Ok(())
    }
}
