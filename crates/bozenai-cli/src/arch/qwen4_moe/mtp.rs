//! Multi-token-prediction head (Qwen4 native hyper-connection MTP): one decoder layer + input fusion, shared embedding / lm_head.
use super::attn::{AttnWeights, KvCache};
use super::gdn::linear;
use super::hc::{inject, HcWeights, H, HC};
use super::model::{Model, Scratch, VOCAB};
use super::moe::MoeWeights;
use crate::Store;
use kernels::qwen4_moe::Kernels;
use kernels::{Pass, QWeight, View};
use metal_rt::{Buffer, Device};

pub struct Mtp<'a> {
    pub fc_e: QWeight<'a>, pub fc_h: QWeight<'a>, pub norm_e: View<'a>, pub norm_h: View<'a>,
    pub attn_hc: HcWeights<'a>, pub mlp_hc: HcWeights<'a>, pub attn: AttnWeights<'a>, pub moe: MoeWeights<'a>, pub mixer: HcWeights<'a>,
    /// reduced-vocabulary output head used only for drafting (verification always uses the full lm_head)
    pub draft: Option<DraftHead>,
    /// sampled drafting (temperature, top_p, top_k, seed) and the RNG salt of the next forward_spec_n call; None = greedy drafts
    pub dsample: std::cell::Cell<Option<(f32, f32, u32, u32)>>, pub dsalt: std::cell::Cell<u32>,
}

/// Rows of the lm_head for the `n` most frequent tokens (same quantization), plus the row -> token id map.
pub struct DraftHead { pub w: Buffer, pub s: Buffer, pub b: Buffer, pub map: Buffer, pub n: usize, pub bits: u32, pub gs: u32, pub k: usize,
                      /// sampled drafting scratch: top-k candidates and the q distribution of each row ([4][64])
                      pub cidx: Buffer, pub cval: Buffer, pub qid: Buffer, pub qp: Buffer }
impl DraftHead {
    pub fn qw(&self) -> kernels::QWeight<'_> { kernels::QWeight { w: View::new(&self.w), scales: View::new(&self.s), biases: View::new(&self.b), bits: self.bits, group_size: self.gs, n: self.n, k: self.k } }
}

pub struct MtpState { pub kv: KvCache, pub sc: Scratch, e: Buffer, en: Buffer, pe: Buffer, hn: Buffer, ph: Buffer, pub tok: Buffer }

impl<'a> Mtp<'a> {
    pub fn load(st: &'a Store) -> Result<Self, String> {
        let pre = "mtp.layers.0";
        Ok(Self { fc_e: st.qweight("mtp.fc_embedding")?, fc_h: st.qweight("mtp.fc_hidden")?,
                  norm_e: st.view("mtp.pre_fc_norm_embedding.weight")?, norm_h: st.view("mtp.pre_fc_norm_hidden.weight")?,
                  attn_hc: HcWeights::load(st, &format!("{pre}.attn_hyper_connection"), true)?, mlp_hc: HcWeights::load(st, &format!("{pre}.mlp_hyper_connection"), true)?,
                  attn: super::attn::load_at(st, &format!("{pre}.self_attn"))?, moe: MoeWeights::load(st, &format!("{pre}.mlp"))?,
                  mixer: HcWeights::load(st, "mtp.hyper_connection_mixer", false)?, draft: None, dsample: std::cell::Cell::new(None), dsalt: std::cell::Cell::new(0) })
    }
}

impl MtpState {
    pub fn new(dev: &Device, cap: usize, max_t: usize) -> Result<Self, String> {
        let r = max_t.div_ceil(super::gdn::PAD) * super::gdn::PAD; let a = |n: usize| dev.alloc(n * 2);
        let mut sc = Scratch::new(dev, max_t)?; sc.ensure_prefill(dev, cap)?;
        Ok(Self { kv: KvCache::new(dev, cap)?, sc, e: a(r * H)?, en: a(r * H)?, pe: a(r * H)?, hn: a(r * HC * H)?, ph: a(r * HC * H)?, tok: dev.alloc(64)? })
    }
    pub fn reset(&mut self) { self.kv.len = 0; }
}

fn v(b: &Buffer) -> View<'_> { View::new(b) }

impl Mtp<'_> {
    /// Process `t` MTP positions: token ids `ids` (the tokens that FOLLOW each position) and the main model's pre-mixer hidden rows
    /// `hidden` ([t, 4H]). Appends to the MTP KV cache. If `out_tok` is given, the greedy draft for the position after the last row is
    /// written there (u32). The pre-mixer output of the last row is left in `ms.sc.hidden`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(&self, m: &Model, k: &mut Kernels, p: &Pass, t: usize, ids: View, hidden: View, ms: &mut MtpState, out_tok: Option<View>) -> Result<(), String> {
        assert!(t <= ms.sc.max_t);
        k.embed_tile(p, t, H, 1, &m.embed, ids, v(&ms.e))?;
        k.rmsnorm(p, t, H, H, 1e-6, v(&ms.e), self.norm_e, v(&ms.en))?;
        linear(k, p, &self.fc_e, t, v(&ms.en), v(&ms.pe))?;
        k.rmsnorm(p, t, HC * H, HC * H, 1e-6, hidden, self.norm_h, v(&ms.hn))?;
        linear(k, p, &self.fc_h, t * HC, v(&ms.hn), v(&ms.ph))?;
        k.mtp_fuse(p, t, v(&ms.pe), v(&ms.ph), v(&ms.sc.hidden))?;
        let sc = &ms.sc;
        let (hid, mixed, injw, branch) = (v(&sc.hidden), v(&sc.mixed), v(&sc.injw), v(&sc.branch));
        self.attn_hc.mix(k, p, t, hid, &sc.hc, mixed, Some(injw))?;
        self.attn.forward(k, p, t, mixed, &sc.attn, &mut ms.kv, branch)?;
        self.mlp_hc.mix_pending(k, p, t, hid, branch, injw, &sc.hc, mixed, Some(injw))?;
        self.moe.forward(k, p, t, mixed, &sc.moe, branch)?;
        inject(k, p, t, branch, hid, injw, hid)?;
        if let Some(out) = out_tok {
            self.mixer.mix(k, p, t, hid, &sc.hc, mixed, None)?;
            let last = View { buf: &sc.mixed, offset: (t - 1) * H * 2 };
            if let Some(d) = &self.draft { k.qmv(p, &d.qw(), 1, last, v(&sc.logits))?; k.argmax_map(p, d.n, v(&sc.logits), View::new(&d.map), out)?; }
            else { k.qmv(p, &m.lm_head, 1, last, v(&sc.logits))?; k.argmax_bf16(p, VOCAB, v(&sc.logits), out)?; }
        }
        Ok(())
    }

    /// GPU-resident speculative step: always 2 MTP positions (ids = [n2, n3] in `mtp_ids`, hidden = main rows 0..1), positions from
    /// ctrl[0]. Writes the greedy next-token guesses for BOTH rows to `out2` (the caller selects by accept flag).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_spec(&self, m: &Model, k: &mut Kernels, p: &Pass, hidden: View, mtp_ids: View, ms: &MtpState, ctrl: View, nb_max: usize, out2: View) -> Result<(), String> {
        self.forward_spec_n(m, k, p, 2, hidden, mtp_ids, ms, ctrl, nb_max, out2)
    }

    /// `t` MTP positions (1..=4) starting at ctrl[0]; `hidden` = `t` rows of pre-mixer hidden ([t, 4H]; may alias `ms.sc.hidden`, which is
    /// read before it is overwritten). The pre-mixer output rows are left in `ms.sc.hidden`; greedy guesses of all rows go to `out` (t u32).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_spec_n(&self, m: &Model, k: &mut Kernels, p: &Pass, t: usize, hidden: View, mtp_ids: View, ms: &MtpState, ctrl: View, nb_max: usize, out2: View) -> Result<(), String> {
        k.embed_tile(p, t, H, 1, &m.embed, mtp_ids, v(&ms.e))?;
        k.rmsnorm(p, t, H, H, 1e-6, v(&ms.e), self.norm_e, v(&ms.en))?;
        linear(k, p, &self.fc_e, t, v(&ms.en), v(&ms.pe))?;
        k.rmsnorm(p, t, HC * H, HC * H, 1e-6, hidden, self.norm_h, v(&ms.hn))?;
        linear(k, p, &self.fc_h, t * HC, v(&ms.hn), v(&ms.ph))?;
        k.mtp_fuse(p, t, v(&ms.pe), v(&ms.ph), v(&ms.sc.hidden))?;
        let sc = &ms.sc;
        let (hid, mixed, injw, branch) = (v(&sc.hidden), v(&sc.mixed), v(&sc.injw), v(&sc.branch));
        self.attn_hc.mix(k, p, t, hid, &sc.hc, mixed, Some(injw))?;
        self.attn.forward_spec(k, p, t, mixed, &sc.attn, &ms.kv, branch, ctrl, nb_max)?;
        self.mlp_hc.mix_pending(k, p, t, hid, branch, injw, &sc.hc, mixed, Some(injw))?;
        self.moe.forward(k, p, t, mixed, &sc.moe, branch)?;
        inject(k, p, t, branch, hid, injw, hid)?;
        self.mixer.mix(k, p, t, hid, &sc.hc, mixed, None)?;
        if let (Some(d), Some((dt, dp, dk, seed))) = (&self.draft, self.dsample.get()) {
            k.qmv(p, &d.qw(), t, mixed, v(&sc.logits))?;
            k.logits_topk(p, t, d.n, dk as usize, v(&sc.logits), v(&d.cidx), v(&d.cval))?;
            k.draft_pick(p, t, dk as usize, dt, dp, seed, self.dsalt.get(), v(&d.cidx), v(&d.cval), v(&d.map), out2, v(&d.qid), v(&d.qp), ctrl)?;
        } else if let Some(d) = &self.draft {
            k.qmv(p, &d.qw(), t, mixed, v(&sc.logits))?;
            for r in 0..t { k.argmax_map(p, d.n, View { buf: &sc.logits, offset: r * d.n * 2 }, View::new(&d.map), View { buf: out2.buf, offset: out2.offset + r * 4 })?; }
        } else {
            k.qmv(p, &m.lm_head, t, mixed, v(&sc.logits))?;
            for r in 0..t { k.argmax_bf16(p, VOCAB, View { buf: &sc.logits, offset: r * VOCAB * 2 }, View { buf: out2.buf, offset: out2.offset + r * 4 })?; }
        }
        Ok(())
    }
}

const DRAFT_VOCAB: usize = 65536;

/// The MTP head plus its reduced-vocabulary draft head (BOZEN_DRAFT_VOCAB rows of the lm_head, ranked by token frequency).
pub fn load_with_draft<'a>(st: &'a Store, dev: &Device, model: &std::path::Path) -> Result<Mtp<'a>, String> {
    let mut m = Mtp::load(st)?;
    let vd: usize = std::env::var("BOZEN_DRAFT_VOCAB").ok().and_then(|v| v.parse().ok()).unwrap_or(DRAFT_VOCAB);
    if vd == 0 || vd >= VOCAB { return Ok(m); }
    let rank = crate::draft_ranking(model)?;
    let lm = st.qweight("language_model.lm_head")?;
    let (k, bits, gs) = (lm.k, lm.bits, lm.group_size);
    let rowb = k * bits as usize / 8; let g = k / gs as usize;
    let mut ids: Vec<u32> = rank[..vd].to_vec(); ids.sort();
    let mut w = vec![0u8; vd * rowb]; let mut sc = vec![0u8; vd * g * 2]; let mut bi = vec![0u8; vd * g * 2];
    let (wp, sp, bp) = (unsafe { metal_rt::contents_ptr(lm.w.buf).add(lm.w.offset) }, unsafe { metal_rt::contents_ptr(lm.scales.buf).add(lm.scales.offset) }, unsafe { metal_rt::contents_ptr(lm.biases.buf).add(lm.biases.offset) });
    for (r, &id) in ids.iter().enumerate() { unsafe {
        std::ptr::copy_nonoverlapping(wp.add(id as usize * rowb), w.as_mut_ptr().add(r * rowb), rowb);
        std::ptr::copy_nonoverlapping(sp.add(id as usize * g * 2), sc.as_mut_ptr().add(r * g * 2), g * 2);
        std::ptr::copy_nonoverlapping(bp.add(id as usize * g * 2), bi.as_mut_ptr().add(r * g * 2), g * 2);
    } }
    let map: Vec<u8> = ids.iter().flat_map(|x| x.to_le_bytes()).collect();
    m.draft = Some(DraftHead { w: dev.buffer_from_bytes(&w)?, s: dev.buffer_from_bytes(&sc)?, b: dev.buffer_from_bytes(&bi)?, map: dev.buffer_from_bytes(&map)?, n: vd, bits, gs, k,
        cidx: dev.alloc(4 * 64 * 4)?, cval: dev.alloc(4 * 64 * 4)?, qid: dev.alloc(4 * 64 * 4)?, qp: dev.alloc(4 * 64 * 4)? });
    Ok(m)
}
