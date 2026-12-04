//! Whole-model forward (text only): embed -> 40 layers (HC residuals, GDN/attention, MoE, PLE) -> HC mixer -> lm_head.
use super::attn::{AttnScratch, AttnWeights, KvCache};
use super::gdn::{GdnScratch, GdnState, GdnWeights, PAD};
use super::hc::{inject, HcScratch, HcWeights, Pending, H, HC};
use super::moe::{MoeScratch, MoeWeights};
use super::ple::{bf16_bits, PleGpu, PleScratch, PleState, PleTable, PleWeights};
use crate::Store;
use kernels::qwen4_moe::Kernels;
use kernels::{QWeight, View};
use metal_rt::{Buffer, Device};

pub const LAYERS: usize = 40;
pub const VOCAB: usize = 248320;
pub const PLE_LAYER: usize = 1;
/// Dispatches per profiled stage (diagnostics for `q4m-profile`).
pub static STAGE_DISP: std::sync::Mutex<std::collections::BTreeMap<String, usize>> = std::sync::Mutex::new(std::collections::BTreeMap::new());
/// Prefill chunks of at least this many tokens gather their PLE rows on the GPU.
/// Prefill chunk (tokens per pass): 8192 measured +8% prefill over 4096 on this model, 16384 another +1.5% at 16k-32k (weights are read once per chunk); BOZEN_CHUNK overrides.
pub fn prefill_chunk() -> usize { std::env::var("BOZEN_CHUNK").ok().and_then(|v| v.parse().ok()).unwrap_or(16384) }
pub const GPU_PLE_MIN_T: usize = 64;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Pend { None, Branch, Moe }

pub enum Mixer<'a> { Gdn(GdnWeights<'a>), Attn(AttnWeights<'a>) }
pub struct Layer<'a> { pub attn_hc: HcWeights<'a>, pub mlp_hc: HcWeights<'a>, pub mixer: Mixer<'a>, pub moe: MoeWeights<'a> }

pub struct Model<'a> {
    pub embed: QWeight<'a>, pub lm_head: QWeight<'a>, pub final_mixer: HcWeights<'a>,
    pub layers: Vec<Layer<'a>>, pub ple: PleWeights<'a>, pub table: PleTable<'a>,
    /// GPU view of the PLE tables (built on first use)
    pub ple_gpu: std::sync::OnceLock<PleGpu>,
}

pub struct Scratch {
    pub ids: Buffer, pub hidden: Buffer, pub mixed: Buffer, pub injw: Buffer, pub branch: Buffer,
    pub hc: HcScratch, pub gdn: GdnScratch, pub attn: AttnScratch, pub moe: MoeScratch, pub ple: PleScratch,
    pub logits: Buffer, pub token: Buffer, pub max_t: usize,
}
impl Scratch {
    pub fn new(dev: &Device, max_t: usize) -> Result<Self, String> {
        let r = max_t.div_ceil(PAD) * PAD;
        Ok(Self { ids: dev.alloc(r * 4)?, hidden: dev.alloc(r * HC * H * 2)?, mixed: dev.alloc(r * H * 2)?, injw: dev.alloc(r * 16 * 2)?, branch: dev.alloc(r * H * 2)?,
                  hc: HcScratch::new(dev, max_t)?, gdn: GdnScratch::new(dev, max_t)?, attn: AttnScratch::new(dev, max_t)?, moe: MoeScratch::new(dev, max_t)?,
                  ple: PleScratch::new(dev, max_t)?, logits: dev.alloc(VOCAB * 2 * 8 + 64)?, token: dev.alloc(64)?, max_t })
    }
}

impl Scratch {
    /// Enable sparse prefill attention for chunks up to `self.max_t` tokens and contexts up to `cap` tokens.
    pub fn ensure_prefill(&mut self, dev: &Device, cap: usize) -> Result<(), String> { let t = self.max_t; self.attn.ensure_prefill(dev, t, cap) }
}

/// Image features of a vision request: `feats` [rows, H] bf16 replace the embeddings of the prompt tokens whose absolute
/// indices are `abs` (sorted; `pos` = the same indices as u32 on the GPU).
pub struct VisEmbed { pub feats: Buffer, pub pos: Buffer, pub abs: Vec<usize> }

pub struct SeqState { pub gdn: Vec<GdnState>, pub kv: Vec<KvCache>, pub ple: PleState, pub pos: usize,
    /// vision request: image features to scatter during prefill (None for text)
    pub vis: Option<std::rc::Rc<VisEmbed>>,
    /// PLE rows of the next prefill chunk, gathered on the CPU while the GPU ran the previous chunk: (tokens, context in, rows)
    pub ple_next: Option<(Vec<u32>, [i64; 2], Vec<u16>)> }
impl SeqState {
    pub fn new(dev: &Device, cap: usize) -> Result<Self, String> {
        Ok(Self { gdn: (0..30).map(|_| GdnState::new(dev)).collect::<Result<_, _>>()?, kv: (0..10).map(|_| KvCache::new(dev, cap)).collect::<Result<_, _>>()?,
                  ple: PleState::new(dev)?, pos: 0, ple_next: None, vis: None })
    }
    /// Make the stateful layers also save their state after the first row of the next call (speculative verification).
    pub fn set_save_mid(&mut self, on: bool) { self.set_save_mid_n(on, 1); }
    /// Snapshot the stateful layers' state after each of the first `n` rows of the next call (speculative verification of n+1 rows).
    pub fn set_save_mid_n(&mut self, on: bool, n: usize) { for g in &mut self.gdn { g.save_mid = on; g.nmid = n; } self.ple.save_mid = on; self.ple.nmid = n; }

    /// Roll the sequence back to "after the first row of the last verified pair": restore saved GDN / PLE states, drop one KV position.
    pub fn encode_restore(&mut self, k: &mut Kernels, p: &kernels::Pass) -> Result<(), String> {
        for g in &self.gdn {
            k.copy_u32(p, 128 * 128 * 32, View::new(&g.rec_mid), View::new(&g.rec))?;
            k.copy_u32(p, 3 * 8192 / 2, View::new(&g.conv_mid), View::new(&g.conv[g.cur]))?;
        }
        k.copy_u32(p, 9 * 8192 / 2, View::new(&self.ple.conv_mid), View::new(&self.ple.conv[self.ple.cur]))?;   // 9 rows x 8192 bf16 = 36864 words
        for c in &mut self.kv { c.len -= 1; }
        self.pos -= 1;
        Ok(())
    }

    pub fn reset(&mut self) { self.set_save_mid_n(false, 1); for g in &mut self.gdn { g.reset(); g.cur = 0; g.defer = false; } for c in &mut self.kv { c.len = 0; } self.ple.zero(); self.ple.cur = 0; self.ple.ctx = [super::ple::EOS; 2]; self.pos = 0; self.ple_next = None; self.vis = None; }
}

impl<'a> Model<'a> {
    pub fn load(st: &'a Store) -> Result<Self, String> {
        let mut layers = Vec::new();
        for l in 0..LAYERS {
            let pre = format!("language_model.model.layers.{l}");
            let mixer = if (l + 1) % 4 != 0 { Mixer::Gdn(super::gdn::load(st, l)?) } else { Mixer::Attn(super::attn::load(st, l)?) };
            layers.push(Layer { attn_hc: HcWeights::load(st, &format!("{pre}.attn_hyper_connection"), true)?, mlp_hc: HcWeights::load(st, &format!("{pre}.mlp_hyper_connection"), true)?,
                                mixer, moe: MoeWeights::load(st, &format!("{pre}.mlp"))? });
        }
        Ok(Self { embed: st.qweight("language_model.model.embed_tokens")?, lm_head: st.qweight("language_model.lm_head")?,
                  final_mixer: HcWeights::load(st, "language_model.model.hyper_connection_mixer", false)?, layers,
                  ple: PleWeights::load(st, &format!("language_model.model.layers.{PLE_LAYER}.ple"))?,
                  table: PleTable::new(st, PLE_LAYER, VOCAB as u64, 0, 1234, 10_000_000), ple_gpu: Default::default() })
    }

    fn v(b: &Buffer) -> View<'_> { View::new(b) }

    /// Segments (consumption order) of layer `li`'s dynamic-free weights: HC matrices, mixer projections, router + shared expert.
    fn layer_segments(&self, li: usize) -> Vec<(Buffer, usize, usize)> {
        let mut v: Vec<(Buffer, usize, usize)> = Vec::new();
        let q = |v: &mut Vec<(Buffer, usize, usize)>, w: &kernels::QWeight| v.push((w.w.buf.clone(), w.w.offset, w.n * w.k * w.bits as usize / 8));
        let l = &self.layers[li];
        q(&mut v, &l.attn_hc.down); q(&mut v, &l.attn_hc.up);
        match &l.mixer {
            Mixer::Gdn(w) => { q(&mut v, &w.qkv); q(&mut v, &w.z); q(&mut v, &w.out); }
            Mixer::Attn(w) => { q(&mut v, &w.q); q(&mut v, &w.k); q(&mut v, &w.v); q(&mut v, &w.o); }
        }
        q(&mut v, &l.mlp_hc.down); q(&mut v, &l.mlp_hc.up);
        q(&mut v, &l.moe.s_gate); q(&mut v, &l.moe.s_up); q(&mut v, &l.moe.s_down);
        v
    }

    /// Encode one decoder layer. `pend_in` says what residual update from the previous layer is still pending (not yet applied to
    /// `sc.hidden`); `defer_out` leaves this layer's final residual update pending for the consumer to fuse. Returns the new pending state.
    #[allow(clippy::too_many_arguments)]
    pub fn layer(&self, k: &mut Kernels, p: &kernels::Pass, li: usize, t: usize, sc: &Scratch, st: &mut SeqState, pend_in: Pend, defer_out: bool) -> Result<Pend, String> {
        self.layer_ex(k, p, li, t, sc, st, pend_in, defer_out, None)
    }

    /// `ctrl = Some((control buffer, grid bound))` selects the GPU-resident speculative attention (t == 2).
    #[allow(clippy::too_many_arguments)]
    pub fn layer_ex(&self, k: &mut Kernels, p: &kernels::Pass, li: usize, t: usize, sc: &Scratch, st: &mut SeqState, pend_in: Pend, defer_out: bool, ctrl: Option<(&Buffer, usize)>) -> Result<Pend, String> {
        let (hid, mixed, injw, branch) = (Self::v(&sc.hidden), Self::v(&sc.mixed), Self::v(&sc.injw), Self::v(&sc.branch));
        let l = &self.layers[li];
        if t == 1 && li + 1 < LAYERS && std::env::var("BOZEN_PREFETCH").is_ok() { // experiment: slower in practice, off by default
            let chunk = std::env::var("BOZEN_PF_CHUNK").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(4 << 20);
            p.set_prefetch(Some(k.prefetch_plan(self.layer_segments(li + 1), chunk)?));
        } else { p.set_prefetch(None); }
        let fused_small = t <= super::hc::FUSED_MAX_T && std::env::var("BOZEN_NO_HCFUSE").is_err() && std::env::var("BOZEN_NO_MOEFUSE").is_err();
        let mut pend = pend_in;
        if li == PLE_LAYER {
            if pend != Pend::None { assert!(pend == Pend::Branch); inject(k, p, t, branch, hid, injw, hid)?; pend = Pend::None; }
            self.ple.forward(k, p, t, hid, &sc.ple, &mut st.ple)?;
            k.add_bf16(p, t * HC * H, hid, Self::v(&sc.ple.delta))?;
        }
        match pend {
            Pend::None => l.attn_hc.mix(k, p, t, hid, &sc.hc, mixed, Some(injw))?,
            Pend::Branch => l.attn_hc.mix_pending(k, p, t, hid, branch, injw, &sc.hc, mixed, Some(injw))?,
            Pend::Moe => l.attn_hc.mix_pending_src(k, p, t, hid, Pending::Moe { down: Self::v(&sc.moe.down), scores: Self::v(&sc.moe.scores), shared: Self::v(&sc.moe.shared), sgate: Self::v(&sc.moe.sgate) }, injw, &sc.hc, mixed, Some(injw))?,
        }
        let gi = li - li / 4; // index among GDN layers is li - (number of attention layers before li)
        let skip = if ctrl.is_some() { std::env::var("SPEC_SKIP").unwrap_or_default() } else { String::new() };
        if !(skip.contains("gdn") && matches!(l.mixer, Mixer::Gdn(_))) && !(skip.contains("attn") && matches!(l.mixer, Mixer::Attn(_))) { match &l.mixer {
            Mixer::Gdn(w) => w.forward(k, p, t, mixed, &sc.gdn, &mut st.gdn[gi], branch)?,
            Mixer::Attn(w) => match ctrl {
                Some((cb, nbm)) => w.forward_spec(k, p, t, mixed, &sc.attn, &st.kv[li / 4], branch, Self::v(cb), nbm)?,
                None => w.forward(k, p, t, mixed, &sc.attn, &mut st.kv[li / 4], branch)?,
            },
        } }
        l.mlp_hc.mix_pending(k, p, t, hid, branch, injw, &sc.hc, mixed, Some(injw))?;
        // The un-combined MoE can only be deferred into a fused norm kernel (decode-sized batches) and not into the PLE layer.
        if defer_out && fused_small && li + 1 != PLE_LAYER {
            if !skip.contains("moe") { l.moe.forward_nocombine(k, p, t, mixed, &sc.moe)?; }
            return Ok(Pend::Moe);
        }
        l.moe.forward(k, p, t, mixed, &sc.moe, branch)?;
        if defer_out { Ok(Pend::Branch) } else { inject(k, p, t, branch, hid, injw, hid)?; Ok(Pend::None) }
    }

    /// Vision requests: overwrite the embedded rows of this chunk's image-pad tokens with the image features.
    fn scatter_vis(&self, k: &mut Kernels, p: &kernels::Pass, t: usize, sc: &Scratch, st: &SeqState) -> Result<(), String> {
        let Some(vis) = st.vis.as_ref() else { return Ok(()) };
        let (lo, hi) = (vis.abs.partition_point(|&a| a < st.pos), vis.abs.partition_point(|&a| a < st.pos + t));
        if hi > lo {
            k.vision_scatter(p, hi - lo, H, HC, st.pos, View { buf: &vis.feats, offset: lo * H * 2 }, View { buf: &vis.pos, offset: lo * 4 }, Self::v(&sc.hidden))?;
        }
        Ok(())
    }

    /// Prepare ids + PLE rows on the CPU (writes into scratch buffers).
    /// Stage the chunk's token ids and its PLE rows. Chunks of `GPU_PLE_MIN_T` tokens or more gather their rows on the GPU
    /// (`gpu_ple`, encoded by the caller at the start of its pass; returns the two tokens before the chunk); shorter ones on the CPU.
    pub fn prepare(&self, tokens: &[u32], sc: &Scratch, st: &mut SeqState) -> Option<[i64; 2]> {
        let t = tokens.len();
        unsafe { std::ptr::copy_nonoverlapping(tokens.as_ptr(), metal_rt::contents_ptr(&sc.ids) as *mut u32, t) };
        if t >= GPU_PLE_MIN_T && std::env::var("BOZEN_NO_GPU_PLE").is_err() {
            let before = st.ple.ctx;
            let mut h: Vec<i64> = before.to_vec(); h.extend(tokens.iter().map(|&x| x as i64));
            st.ple.ctx = [h[h.len() - 2], h[h.len() - 1]];
            st.ple_next = None;
            return Some(before);
        }
        self.prepare_cpu(tokens, sc, st);
        None
    }

    /// Encode the GPU gather of the PLE rows of the staged chunk into `sc.ple.emb`.
    pub fn gpu_ple(&self, k: &mut Kernels, p: &kernels::Pass, t: usize, sc: &Scratch, before: [i64; 2]) -> Result<(), String> {
        let gpu = match self.ple_gpu.get() { Some(g) => g, None => { let g = self.table.gpu(&k.dev)?; let _ = self.ple_gpu.set(g); self.ple_gpu.get().unwrap() } };
        k.ple_prefill(p, t, Self::v(&sc.ids), Self::v(&gpu.tab), Self::v(&gpu.shard_ptrs), Self::v(&sc.ple.emb), before[0], before[1], &gpu.keep)
    }

    fn prepare_cpu(&self, tokens: &[u32], sc: &Scratch, st: &mut SeqState) {
        let t = tokens.len();
        if let Some((toks, ctx, emb)) = st.ple_next.take() {
            if toks == tokens && ctx == st.ple.ctx {   // prefetched while the previous chunk ran on the GPU
                unsafe { std::ptr::copy_nonoverlapping(emb.as_ptr(), metal_rt::contents_ptr(&sc.ple.emb) as *mut u16, emb.len()) };
                let mut h: Vec<i64> = ctx.to_vec(); h.extend(tokens.iter().map(|&x| x as i64));
                st.ple.ctx = [h[h.len() - 2], h[h.len() - 1]];
                return;
            }
        }
        let mut emb = vec![0u16; t * H];
        st.ple.ctx = self.table.gather(tokens, st.ple.ctx, &mut emb);
        unsafe { std::ptr::copy_nonoverlapping(emb.as_ptr(), metal_rt::contents_ptr(&sc.ple.emb) as *mut u16, emb.len()) };
        let _ = bf16_bits;
    }

    /// Gather the PLE rows of the chunk that follows the one just prepared (CPU; call while the GPU runs the current chunk).
    pub fn prefetch_ple(&self, next: &[u32], st: &mut SeqState) {
        if next.len() >= GPU_PLE_MIN_T && std::env::var("BOZEN_NO_GPU_PLE").is_err() { return; }
        let mut emb = vec![0u16; next.len() * H];
        let ctx = st.ple.ctx;
        self.table.gather(next, ctx, &mut emb);
        st.ple_next = Some((next.to_vec(), ctx, emb));
    }

    /// Encode a non-final prefill chunk (no output head) into a pass that the caller may extend and must commit.
    pub fn encode_chunk(&self, k: &mut Kernels, tokens: &[u32], sc: &Scratch, st: &mut SeqState) -> Result<kernels::Pass, String> {
        let t = tokens.len();
        assert!(t <= sc.max_t);
        let gp = self.prepare(tokens, sc, st);
        let p = k.begin()?;
        if let Some(c) = gp { self.gpu_ple(k, &p, t, sc, c)?; }
        k.embed_tile(&p, t, H, HC, &self.embed, Self::v(&sc.ids), Self::v(&sc.hidden))?;
        self.scatter_vis(k, &p, t, sc, st)?;
        let mut pend = Pend::None;
        for li in 0..LAYERS { pend = self.layer(k, &p, li, t, sc, st, pend, true)?; }
        match pend { Pend::Branch => inject(k, &p, t, Self::v(&sc.branch), Self::v(&sc.hidden), Self::v(&sc.injw), Self::v(&sc.hidden))?, Pend::Moe => panic!("deferred MoE at end of a non-final chunk"), Pend::None => {} }
        st.pos += t;
        Ok(p)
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
        let gp = self.prepare(tokens, sc, st);
        let t_prep = t_cpu0.elapsed();
        let p = k.begin()?;
        if let Some(c) = gp { self.gpu_ple(k, &p, t, sc, c)?; }
        k.embed_tile(&p, t, H, HC, &self.embed, Self::v(&sc.ids), Self::v(&sc.hidden))?;
        self.scatter_vis(k, &p, t, sc, st)?;
        let mut pass = Some(p);
        let mut pend = Pend::None;
        for li in 0..LAYERS {
            let p = match pass.take() { Some(p) => p, None => k.begin()? };
            let dbg = debug.is_some();
            pend = self.layer(k, &p, li, t, sc, st, pend, !dbg)?;
            if let Some(cb) = debug.as_deref_mut() { p.finish()?; cb(li, sc); } else { pass = Some(p); }
        }
        let p = match pass.take() { Some(p) => p, None => k.begin()? };
        if !want_logits {
            match pend { Pend::Branch => inject(k, &p, t, Self::v(&sc.branch), Self::v(&sc.hidden), Self::v(&sc.injw), Self::v(&sc.hidden))?, Pend::Moe => panic!("deferred MoE at end of a non-final chunk"), Pend::None => {} }
            let t_enc = t_cpu0.elapsed();
            let gpu_s = p.finish_timed()?;
            if std::env::var("BOZEN_TIMING").is_ok() { eprintln!("chunk t={t}: prepare(PLE) {:.1} ms, encode {:.1} ms (cumulative), GPU {:.1} ms, wall {:.1} ms", t_prep.as_secs_f64() * 1e3, t_enc.as_secs_f64() * 1e3, gpu_s * 1e3, t_cpu0.elapsed().as_secs_f64() * 1e3); }
            st.pos += t; return Ok(0);
        }
        self.final_mix(k, &p, t, sc, pend)?;
        let last = View { buf: &sc.mixed, offset: (t - 1) * H * 2 };
        k.qmv(&p, &self.lm_head, 1, last, Self::v(&sc.logits))?;
        k.argmax_bf16(&p, VOCAB, Self::v(&sc.logits), Self::v(&sc.token))?;
        let t_enc = t_cpu0.elapsed();
        let gpu_s = p.finish_timed()?;
        if std::env::var("BOZEN_TIMING").is_ok() {
            eprintln!("t={t} final chunk: prepare(PLE) {:.2} ms, encode {:.2} ms (cumulative), GPU {:.2} ms, wall {:.2} ms", t_prep.as_secs_f64() * 1e3, t_enc.as_secs_f64() * 1e3, gpu_s * 1e3, t_cpu0.elapsed().as_secs_f64() * 1e3);
        }
        st.pos += t;
        Ok(unsafe { *(metal_rt::contents_ptr(&sc.token) as *const u32) })
    }

    /// Teacher-forcing helper: the normal chunked prefill, but returns the logits (bf16, [rows, VOCAB]) of the last `rows` positions in `out`.
    pub fn forward_tail_logits(&self, k: &mut Kernels, tokens: &[u32], sc: &Scratch, st: &mut SeqState, rows: usize, out: &Buffer) -> Result<(), String> {
        let t = tokens.len();
        assert!(t <= sc.max_t && rows <= t);
        let gp = self.prepare(tokens, sc, st);
        let p = k.begin()?;
        if let Some(c) = gp { self.gpu_ple(k, &p, t, sc, c)?; }
        k.embed_tile(&p, t, H, HC, &self.embed, Self::v(&sc.ids), Self::v(&sc.hidden))?;
        let mut pass = Some(p);
        let mut pend = Pend::None;
        for li in 0..LAYERS {
            let p = match pass.take() { Some(p) => p, None => k.begin()? };
            pend = self.layer(k, &p, li, t, sc, st, pend, true)?;
            pass = Some(p);
        }
        let p = match pass.take() { Some(p) => p, None => k.begin()? };
        self.final_mix(k, &p, t, sc, pend)?;
        let tail = View { buf: &sc.mixed, offset: (t - rows) * H * 2 };
        super::gdn::linear(k, &p, &self.lm_head, rows, tail, Self::v(out))?;
        p.finish()?;
        st.pos += t;
        Ok(())
    }

    /// Stage-by-stage GPU time of one forward over `tokens` (each stage in its own command buffer). Returns label -> seconds.
    pub fn profile(&self, k: &mut Kernels, tokens: &[u32], sc: &Scratch, st: &mut SeqState) -> Result<std::collections::BTreeMap<String, f64>, String> {
        use std::collections::BTreeMap;
        let t = tokens.len();
        let gp = self.prepare(tokens, sc, st);
        if let Some(c) = gp { let p = k.begin()?; self.gpu_ple(k, &p, t, sc, c)?; p.finish()?; }
        let mut acc: BTreeMap<String, f64> = BTreeMap::new();
        macro_rules! stage { ($label:expr, |$p:ident| $body:expr) => {{
            let c0 = kernels::DISPATCHES.load(std::sync::atomic::Ordering::Relaxed); let $p = k.begin()?; $body; let dt = $p.finish_timed()?; *acc.entry($label.to_string()).or_default() += dt; *STAGE_DISP.lock().unwrap().entry($label.to_string()).or_default() += kernels::DISPATCHES.load(std::sync::atomic::Ordering::Relaxed) - c0;
        }}; }
        { let p = k.begin()?; k.embed_tile(&p, t, H, HC, &self.embed, Self::v(&sc.ids), Self::v(&sc.hidden))?; *acc.entry("embed".into()).or_default() += p.finish_timed()?; }
        let (hid, mixed, injw, branch) = (Self::v(&sc.hidden), Self::v(&sc.mixed), Self::v(&sc.injw), Self::v(&sc.branch));
        for li in 0..LAYERS {
            let l = &self.layers[li];
            let mut pending = li > 0;
            if li == PLE_LAYER {
                if pending { stage!("inject", |p| inject(k, &p, t, branch, hid, injw, hid)?); pending = false; }
                stage!("ple", |p| { self.ple.forward(k, &p, t, hid, &sc.ple, &mut st.ple)?; k.add_bf16(&p, t * HC * H, hid, Self::v(&sc.ple.delta))?; });
            }
            if pending { stage!("hc (attn block)", |p| l.attn_hc.mix_pending(k, &p, t, hid, branch, injw, &sc.hc, mixed, Some(injw))?); }
            else { stage!("hc (attn block)", |p| l.attn_hc.mix(k, &p, t, hid, &sc.hc, mixed, Some(injw))?); }
            let gi = li - li / 4;
            match &l.mixer {
                Mixer::Gdn(w) if t > 8 && std::env::var("SUBPROF").is_ok() => w.forward_timed(k, t, mixed, &sc.gdn, &mut st.gdn[gi], branch, &mut acc)?,
                Mixer::Gdn(w) => stage!("gdn", |p| w.forward(k, &p, t, mixed, &sc.gdn, &mut st.gdn[gi], branch)?),
                Mixer::Attn(w) if std::env::var("SUBPROF").is_ok() && (st.kv[li / 4].len + t) / 4 > super::attn::IDX_BUDGET_BLOCKS && t > 8 => w.forward_timed(k, t, mixed, &sc.attn, &mut st.kv[li / 4], branch, &mut acc)?,
                Mixer::Attn(w) => stage!("full attention", |p| w.forward(k, &p, t, mixed, &sc.attn, &mut st.kv[li / 4], branch)?),
            }
            if t >= 128 && std::env::var("SUBPROF").is_ok() { l.mlp_hc.mix_pending_timed(k, t, hid, branch, injw, &sc.hc, mixed, Some(injw), &mut acc)?; }
            else { stage!("hc (mlp block)", |p| l.mlp_hc.mix_pending(k, &p, t, hid, branch, injw, &sc.hc, mixed, Some(injw))?); }
            if t >= 128 && std::env::var("SUBPROF").is_ok() { l.moe.forward_timed(k, t, mixed, &sc.moe, branch, &mut acc)?; }
            else { stage!("moe", |p| l.moe.forward(k, &p, t, mixed, &sc.moe, branch)?); }
        }
        stage!("inject", |p| inject(k, &p, t, branch, hid, injw, hid)?);
        stage!("final mixer", |p| self.final_mixer.mix(k, &p, t, hid, &sc.hc, mixed, None)?);
        let last = View { buf: &sc.mixed, offset: (t - 1) * H * 2 };
        stage!("lm_head+argmax", |p| { k.qmv(&p, &self.lm_head, 1, last, Self::v(&sc.logits))?; k.argmax_bf16(&p, VOCAB, Self::v(&sc.logits), Self::v(&sc.token))?; });
        st.pos += t;
        Ok(acc)
    }

    pub fn final_mix(&self, k: &mut Kernels, p: &kernels::Pass, t: usize, sc: &Scratch, pend: Pend) -> Result<(), String> {
        let (hid, mixed, injw) = (Self::v(&sc.hidden), Self::v(&sc.mixed), Self::v(&sc.injw));
        match pend {
            Pend::None => self.final_mixer.mix(k, p, t, hid, &sc.hc, mixed, None),
            Pend::Branch => self.final_mixer.mix_pending(k, p, t, hid, Self::v(&sc.branch), injw, &sc.hc, mixed, None),
            Pend::Moe => self.final_mixer.mix_pending_src(k, p, t, hid, Pending::Moe { down: Self::v(&sc.moe.down), scores: Self::v(&sc.moe.scores), shared: Self::v(&sc.moe.shared), sgate: Self::v(&sc.moe.sgate) }, injw, &sc.hc, mixed, None),
        }
    }

    /// Upload the CPU-side PLE context (previous 2 tokens) to the GPU copy used by pipelined decode.
    pub fn sync_ple_ctx(&self, gpu: &PleGpu, st: &SeqState) {
        unsafe { let p = metal_rt::contents_ptr(&gpu.ctx) as *mut i64; *p = st.ple.ctx[0]; *p.add(1) = st.ple.ctx[1]; }
    }

    /// Encode `n` consecutive decode steps into ONE command buffer without waiting (amortizes submission overhead).
    /// Step i reads its input token from ring slot (slot_in + i) % 8 and writes the greedy next token to (slot_in + i + 1) % 8.
    pub fn decode_enqueue(&self, k: &mut Kernels, sc: &Scratch, st: &mut SeqState, gpu: &PleGpu, slot_in: usize, n: usize) -> Result<kernels::Pending, String> {
        let p = k.begin()?;
        let tok = Self::v(&sc.token);
        for i in 0..n {
            let (sin, sout) = ((slot_in + i) % 8, (slot_in + i + 1) % 8);
            k.ple_decode(&p, tok, Self::v(&gpu.tab), Self::v(&gpu.shard_ptrs), Self::v(&gpu.ctx), Self::v(&sc.ple.emb), sin as u32, &gpu.keep)?;
            k.embed_tile(&p, 1, H, HC, &self.embed, View { buf: &sc.token, offset: sin * 4 }, Self::v(&sc.hidden))?;
            let mut pend = Pend::None;
            for li in 0..LAYERS { pend = self.layer(k, &p, li, 1, sc, st, pend, true)?; }
            self.final_mix(k, &p, 1, sc, pend)?;
            k.qmv(&p, &self.lm_head, 1, Self::v(&sc.mixed), Self::v(&sc.logits))?;
            k.argmax_bf16(&p, VOCAB, Self::v(&sc.logits), View { buf: &sc.token, offset: sout * 4 })?;
            st.pos += 1;
        }
        Ok(p.commit())
    }

    /// Speculative verification: run `tokens` (2..=8 rows) and return the greedy next token after every row. The stateful layers
    /// keep a copy of their state after row 0 so the caller can `encode_restore` when the draft is rejected.
    pub fn forward_verify(&self, k: &mut Kernels, tokens: &[u32], sc: &Scratch, st: &mut SeqState) -> Result<Vec<u32>, String> {
        let t = tokens.len();
        assert!((2..=8).contains(&t));
        st.set_save_mid(true);
        let _ = self.prepare(tokens, sc, st);
        let p = k.begin()?;
        k.embed_tile(&p, t, H, HC, &self.embed, Self::v(&sc.ids), Self::v(&sc.hidden))?;
        let mut pend = Pend::None;
        for li in 0..LAYERS { pend = self.layer(k, &p, li, t, sc, st, pend, true)?; }
        self.final_mix(k, &p, t, sc, pend)?;
        k.qmv(&p, &self.lm_head, t, Self::v(&sc.mixed), Self::v(&sc.logits))?;
        for r in 0..t { k.argmax_bf16(&p, VOCAB, View { buf: &sc.logits, offset: r * VOCAB * 2 }, View { buf: &sc.token, offset: r * 4 })?; }
        p.finish()?;
        st.set_save_mid(false);
        st.pos += t;
        Ok((0..t).map(|r| unsafe { *(metal_rt::contents_ptr(&sc.token) as *const u32).add(r) }).collect())
    }
}
