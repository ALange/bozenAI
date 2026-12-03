//! Whole-model forward (text only): embed -> N layers (HC residuals, GDN or indexed attention, dense MLP) -> HC mixer -> lm_head.
use super::attn::{AttnScratch, AttnWeights, KvCache};
use super::dims::{dims, Dims};
use super::gdn::{GdnScratch, GdnState, GdnWeights, PAD};
use super::hc::{inject, HcScratch, HcWeights, H, HC};
use super::mlp::{MlpScratch, MlpWeights};
use crate::Store;
use kernels::qwen4::Kernels;
use kernels::{QWeight, View};
use metal_rt::{Buffer, Device};

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Pend { None, Branch }

pub enum Mixer<'a> { Gdn(GdnWeights<'a>), Attn(AttnWeights<'a>) }
pub struct Layer<'a> { pub attn_hc: HcWeights<'a>, pub mlp_hc: HcWeights<'a>, pub mixer: Mixer<'a>, pub mlp: MlpWeights<'a> }

pub struct Model<'a> {
    pub embed: QWeight<'a>, pub lm_head: QWeight<'a>, pub final_mixer: HcWeights<'a>,
    pub layers: Vec<Layer<'a>>,
}

pub struct Scratch {
    pub ids: Buffer, pub hidden: Buffer, pub mixed: Buffer, pub injw: Buffer, pub branch: Buffer,
    pub hc: HcScratch, pub gdn: GdnScratch, pub attn: AttnScratch, pub mlp: MlpScratch,
    pub logits: Buffer, pub token: Buffer, pub max_t: usize,
}
impl Scratch {
    pub fn new(dev: &Device, max_t: usize) -> Result<Self, String> {
        let r = max_t.div_ceil(PAD) * PAD;
        Ok(Self { ids: dev.alloc(r * 4)?, hidden: dev.alloc(r * HC * H * 2)?, mixed: dev.alloc(r * H * 2)?, injw: dev.alloc(r * 16 * 2)?, branch: dev.alloc(r * H * 2)?,
                  hc: HcScratch::new(dev, max_t)?, gdn: GdnScratch::new(dev, max_t)?, attn: AttnScratch::new(dev, max_t)?, mlp: MlpScratch::new(dev, max_t)?,
                  logits: dev.alloc(dims().vocab * 2 * 8 + 64)?, token: dev.alloc(64)?, max_t })
    }
    /// Enable sparse prefill attention for chunks up to `self.max_t` tokens and contexts up to `cap` tokens.
    pub fn ensure_prefill(&mut self, dev: &Device, cap: usize) -> Result<(), String> { let t = self.max_t; self.attn.ensure_prefill(dev, t, cap) }
}

/// Per-sequence state: one GDN state per GDN layer, one KV cache per attention layer.
pub struct SeqState { pub gdn: Vec<GdnState>, pub kv: Vec<KvCache>, pub pos: usize }
impl SeqState {
    pub fn new(dev: &Device, cap: usize) -> Result<Self, String> {
        let d = dims();
        Ok(Self { gdn: (0..d.n_gdn).map(|_| GdnState::new(dev)).collect::<Result<_, _>>()?, kv: (0..d.n_attn).map(|_| KvCache::new(dev, cap)).collect::<Result<_, _>>()?, pos: 0 })
    }
    pub fn reset(&mut self) { for g in &mut self.gdn { g.reset(); g.cur = 0; g.defer = false; g.save_mid = false; } for c in &mut self.kv { c.len = 0; } self.pos = 0; }
}

/// Tensor name prefix of the text model inside the checkpoint (MLX layout: `language_model.model.*`).
const PRE: &str = "language_model.model";

impl<'a> Model<'a> {
    pub fn load(st: &'a Store, d: Dims) -> Result<Self, String> {
        super::dims::set(d)?;
        let d = dims();
        let mut layers = Vec::new();
        for l in 0..d.layers {
            let pre = format!("{PRE}.layers.{l}");
            let mixer = if d.is_attn[l] { Mixer::Attn(load_attn(st, &format!("{pre}.self_attn"))?) } else { Mixer::Gdn(load_gdn(st, &format!("{pre}.linear_attn"))?) };
            layers.push(Layer { attn_hc: HcWeights::load(st, &format!("{pre}.attn_hyper_connection"), true)?, mlp_hc: HcWeights::load(st, &format!("{pre}.mlp_hyper_connection"), true)?,
                                mixer, mlp: MlpWeights::load(st, &format!("{pre}.mlp"))? });
        }
        let embed = st.qweight(&format!("{PRE}.embed_tokens"))?;
        if embed.n != d.vocab || embed.k != H { return Err(format!("embed_tokens is {}x{}, expected {}x{H}", embed.n, embed.k, d.vocab)); }
        Ok(Self { embed, lm_head: st.qweight("language_model.lm_head")?, final_mixer: HcWeights::load(st, &format!("{PRE}.hyper_connection_mixer"), false)?, layers })
    }

    fn v(b: &Buffer) -> View<'_> { View::new(b) }

    /// Encode one decoder layer. `pend_in` says what residual update from the previous layer is still pending (not yet applied to
    /// `sc.hidden`); `defer_out` leaves this layer's final residual update pending for the consumer to fuse. Returns the new pending state.
    #[allow(clippy::too_many_arguments)]
    pub fn layer(&self, k: &mut Kernels, p: &kernels::Pass, li: usize, t: usize, sc: &Scratch, st: &mut SeqState, pend_in: Pend, defer_out: bool) -> Result<Pend, String> {
        let (hid, mixed, injw, branch) = (Self::v(&sc.hidden), Self::v(&sc.mixed), Self::v(&sc.injw), Self::v(&sc.branch));
        let l = &self.layers[li];
        let gi = dims().kind_idx[li];
        match pend_in {
            Pend::None => l.attn_hc.mix(k, p, t, hid, &sc.hc, mixed, Some(injw))?,
            Pend::Branch => l.attn_hc.mix_pending(k, p, t, hid, branch, injw, &sc.hc, mixed, Some(injw))?,
        }
        match &l.mixer {
            Mixer::Gdn(w) => w.forward(k, p, t, mixed, &sc.gdn, &mut st.gdn[gi], branch)?,
            Mixer::Attn(w) => w.forward(k, p, t, mixed, &sc.attn, &mut st.kv[gi], branch)?,
        }
        l.mlp_hc.mix_pending(k, p, t, hid, branch, injw, &sc.hc, mixed, Some(injw))?;
        l.mlp.forward(k, p, t, mixed, &sc.mlp, branch)?;
        if defer_out { Ok(Pend::Branch) } else { inject(k, p, t, branch, hid, injw, hid)?; Ok(Pend::None) }
    }

    fn flush(&self, k: &mut Kernels, p: &kernels::Pass, t: usize, sc: &Scratch, pend: Pend) -> Result<(), String> {
        if pend == Pend::Branch { inject(k, p, t, Self::v(&sc.branch), Self::v(&sc.hidden), Self::v(&sc.injw), Self::v(&sc.hidden))?; }
        Ok(())
    }

    /// Run the model on `tokens` (continuing `st`); returns the greedy next token. `debug` is called after each layer
    /// (each layer then runs in its own command buffer).
    pub fn forward(&self, k: &mut Kernels, tokens: &[u32], sc: &Scratch, st: &mut SeqState, debug: Option<&mut dyn FnMut(usize, &Scratch)>) -> Result<u32, String> {
        self.forward_opt(k, tokens, sc, st, debug, true)
    }

    /// `want_logits = false` skips the output head (for non-final prefill chunks).
    pub fn forward_opt(&self, k: &mut Kernels, tokens: &[u32], sc: &Scratch, st: &mut SeqState, mut debug: Option<&mut dyn FnMut(usize, &Scratch)>, want_logits: bool) -> Result<u32, String> {
        let t = tokens.len();
        assert!(t <= sc.max_t);
        let t_cpu0 = std::time::Instant::now();
        unsafe { std::ptr::copy_nonoverlapping(tokens.as_ptr(), metal_rt::contents_ptr(&sc.ids) as *mut u32, t) };
        let p = k.begin()?;
        k.embed_tile(&p, t, H, HC, &self.embed, Self::v(&sc.ids), Self::v(&sc.hidden))?;
        let mut pass = Some(p);
        let mut pend = Pend::None;
        for li in 0..self.layers.len() {
            let p = match pass.take() { Some(p) => p, None => k.begin()? };
            let dbg = debug.is_some();
            pend = self.layer(k, &p, li, t, sc, st, pend, !dbg)?;
            if let Some(cb) = debug.as_deref_mut() { p.finish()?; cb(li, sc); } else { pass = Some(p); }
        }
        let p = match pass.take() { Some(p) => p, None => k.begin()? };
        if !want_logits {
            self.flush(k, &p, t, sc, pend)?;
            let gpu_s = p.finish_timed()?;
            if std::env::var("BOZEN_TIMING").is_ok() { eprintln!("chunk t={t}: GPU {:.1} ms, wall {:.1} ms", gpu_s * 1e3, t_cpu0.elapsed().as_secs_f64() * 1e3); }
            st.pos += t; return Ok(0);
        }
        self.final_mix(k, &p, t, sc, pend)?;
        let last = View { buf: &sc.mixed, offset: (t - 1) * H * 2 };
        k.qmv(&p, &self.lm_head, 1, last, Self::v(&sc.logits))?;
        k.argmax_bf16(&p, dims().vocab, Self::v(&sc.logits), Self::v(&sc.token))?;
        let gpu_s = p.finish_timed()?;
        if std::env::var("BOZEN_TIMING").is_ok() { eprintln!("t={t} final chunk: GPU {:.2} ms, wall {:.2} ms", gpu_s * 1e3, t_cpu0.elapsed().as_secs_f64() * 1e3); }
        st.pos += t;
        Ok(unsafe { *(metal_rt::contents_ptr(&sc.token) as *const u32) })
    }

    /// Logits (bf16, [rows, vocab]) of the last `rows` positions of `tokens`, written to `out` (tests, perplexity).
    pub fn forward_tail_logits(&self, k: &mut Kernels, tokens: &[u32], sc: &Scratch, st: &mut SeqState, rows: usize, out: &Buffer) -> Result<(), String> {
        let t = tokens.len();
        assert!(t <= sc.max_t && rows <= t);
        unsafe { std::ptr::copy_nonoverlapping(tokens.as_ptr(), metal_rt::contents_ptr(&sc.ids) as *mut u32, t) };
        let p = k.begin()?;
        k.embed_tile(&p, t, H, HC, &self.embed, Self::v(&sc.ids), Self::v(&sc.hidden))?;
        let mut pend = Pend::None;
        for li in 0..self.layers.len() { pend = self.layer(k, &p, li, t, sc, st, pend, true)?; }
        self.final_mix(k, &p, t, sc, pend)?;
        let tail = View { buf: &sc.mixed, offset: (t - rows) * H * 2 };
        super::gdn::linear(k, &p, &self.lm_head, rows, tail, Self::v(out))?;
        p.finish()?;
        st.pos += t;
        Ok(())
    }

    pub fn final_mix(&self, k: &mut Kernels, p: &kernels::Pass, t: usize, sc: &Scratch, pend: Pend) -> Result<(), String> {
        let (hid, mixed, injw) = (Self::v(&sc.hidden), Self::v(&sc.mixed), Self::v(&sc.injw));
        match pend {
            Pend::None => self.final_mixer.mix(k, p, t, hid, &sc.hc, mixed, None),
            Pend::Branch => self.final_mixer.mix_pending(k, p, t, hid, Self::v(&sc.branch), injw, &sc.hc, mixed, None),
        }
    }

    /// Encode `n` consecutive decode steps into ONE command buffer without waiting (amortizes submission overhead).
    /// Step i reads its input token from ring slot (slot_in + i) % 8 and writes the greedy next token to (slot_in + i + 1) % 8.
    pub fn decode_enqueue(&self, k: &mut Kernels, sc: &Scratch, st: &mut SeqState, slot_in: usize, n: usize) -> Result<kernels::Pending, String> {
        let p = k.begin()?;
        for i in 0..n {
            let (sin, sout) = ((slot_in + i) % 8, (slot_in + i + 1) % 8);
            k.embed_tile(&p, 1, H, HC, &self.embed, View { buf: &sc.token, offset: sin * 4 }, Self::v(&sc.hidden))?;
            let mut pend = Pend::None;
            for li in 0..self.layers.len() { pend = self.layer(k, &p, li, 1, sc, st, pend, true)?; }
            self.final_mix(k, &p, 1, sc, pend)?;
            k.qmv(&p, &self.lm_head, 1, Self::v(&sc.mixed), Self::v(&sc.logits))?;
            k.argmax_bf16(&p, dims().vocab, Self::v(&sc.logits), View { buf: &sc.token, offset: sout * 4 })?;
            st.pos += 1;
        }
        Ok(p.commit())
    }
}

pub fn load_gdn<'a>(st: &'a Store, pre: &str) -> Result<GdnWeights<'a>, String> {
    Ok(GdnWeights {
        qkv: st.qweight(&format!("{pre}.in_proj_qkv"))?, z: st.qweight(&format!("{pre}.in_proj_z"))?,
        b: st.qweight(&format!("{pre}.in_proj_b"))?, a: st.qweight(&format!("{pre}.in_proj_a"))?, out: st.qweight(&format!("{pre}.out_proj"))?,
        conv_w: st.view(&format!("{pre}.conv1d.weight"))?, a_log: st.view(&format!("{pre}.A_log"))?,
        dt_bias: st.view(&format!("{pre}.dt_bias"))?, norm_w: st.view(&format!("{pre}.norm.weight"))?,
    })
}

pub fn load_attn<'a>(st: &'a Store, pre: &str) -> Result<AttnWeights<'a>, String> {
    Ok(AttnWeights { q: st.qweight(&format!("{pre}.q_proj"))?, k: st.qweight(&format!("{pre}.k_proj"))?, v: st.qweight(&format!("{pre}.v_proj"))?,
        o: st.qweight(&format!("{pre}.o_proj"))?, q_norm: st.view(&format!("{pre}.q_norm.weight"))?, k_norm: st.view(&format!("{pre}.k_norm.weight"))?,
        idx: super::attn::IndexerWeights { qk: st.qweight(&format!("{pre}.indexer.index_qk_proj"))?, q_ln: st.view(&format!("{pre}.indexer.q_layernorm.weight"))?, k_ln: st.view(&format!("{pre}.indexer.k_layernorm.weight"))? } })
}
