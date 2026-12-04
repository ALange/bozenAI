//! Whole-model forward (text only): embed -> 64 layers (GDN / attention, dense SwiGLU MLP) -> final norm -> lm_head.
use super::*;
use super::attn::{AttnScratch, AttnWeights, KvCache};
use super::gdn::{GdnScratch, GdnState, GdnWeights};
use super::mlp::{MlpScratch, MlpWeights};
use kernels::qwen35::Kernels;
use kernels::{Pass, QWeight, View};
use metal_rt::{Buffer, Device};

pub enum Mixer<'a> { Gdn(GdnWeights<'a>), Attn(AttnWeights<'a>) }
pub struct Layer<'a> { pub ln1: View<'a>, pub ln2: View<'a>, pub mlp: MlpWeights<'a>, pub mixer: Mixer<'a> }

pub struct Model<'a> { pub embed: QWeight<'a>, pub lm_head: QWeight<'a>, pub norm_w: View<'a>, pub layers: Vec<Layer<'a>> }

pub struct Scratch { pub ids: Buffer, pub hidden: Buffer, pub normed: Buffer, pub mix: Buffer,
                     pub gdn: GdnScratch, pub attn: AttnScratch, pub mlp: MlpScratch,
                     pub logits: Buffer, pub token: Buffer, pub max_t: usize }
impl Scratch {
    pub fn new(dev: &Device, max_t: usize) -> Result<Self, String> {
        // rows are padded to the GEMM tile height: the tensor-unit kernel reads whole tiles of activations
        let r = max_t.div_ceil(PAD) * PAD;
        Ok(Self { ids: dev.alloc(r * 4)?, hidden: dev.alloc(r * H * 2)?, normed: dev.alloc(r * H * 2)?, mix: dev.alloc(r * H * 2)?,
                  gdn: GdnScratch::new(dev, r)?, attn: AttnScratch::new(dev, r)?, mlp: MlpScratch::new(dev, r)?,
                  logits: dev.alloc(VERIFY_ROWS.max(1) * VOCAB * 2)?, token: dev.alloc(24)?, max_t })
    }
}

/// Rows in one speculative verify round: 1 committed token + up to 4 drafts.
pub const VERIFY_ROWS: usize = 5;

/// Image features of a vision request: `feats` [rows, H] bf16 replace the embeddings of the prompt tokens at the sorted
/// absolute indices `abs` (`pos` = the same as u32 on the GPU).
pub struct VisEmbed { pub feats: Buffer, pub pos: Buffer, pub abs: Vec<usize> }

pub struct SeqState { pub gdn: Vec<GdnState>, pub kv: Vec<KvCache>, pub vis: Option<std::rc::Rc<VisEmbed>> }
impl SeqState {
    /// Snapshot the stateful layers after each of the first `n` rows of the next forward (speculative rollback).
    pub fn set_save_mid(&mut self, n: usize) { for g in &mut self.gdn { g.save_mid = n > 0; g.nmid = n; } }
    /// Roll every stateful layer back to the state after row `row` (0-based) of the last verify round, and drop the KV
    /// rows written past it.
    pub fn rollback(&mut self, k: &mut Kernels, p: &Pass, row: usize, pos: usize) -> Result<(), String> {
        for g in &self.gdn {
            k.copy(p, CONV_DIM * 3 / 2, g.conv_at(row), View::new(&g.conv[g.cur]))?;   // 3 * 10240 bf16 = 15360 words
            k.copy(p, HV * DK * DK, g.rec_at(row), View::new(&g.rec))?;
        }
        for c in &mut self.kv { c.len = pos; }
        Ok(())
    }
}
impl SeqState {
    pub fn new(dev: &Device, cap: usize) -> Result<Self, String> {
        let n_gdn = (0..LAYERS).filter(|l| !is_attn(*l)).count();
        let n_kv = (0..LAYERS).filter(|l| is_attn(*l)).count();
        Ok(Self { gdn: (0..n_gdn).map(|_| GdnState::new(dev)).collect::<Result<_, _>>()?,
                  kv: (0..n_kv).map(|_| KvCache::new(dev, cap)).collect::<Result<_, _>>()?, vis: None })
    }
    pub fn reset(&mut self) { for g in &mut self.gdn { g.reset(); g.cur = 0; g.save_mid = false; } for c in &mut self.kv { c.reset(); } self.vis = None; }
}

impl<'a> Model<'a> {
    /// Every projection the verify pass runs (for `Kernels::pack_verify`).
    /// Same-input groups are packed back to back (one dispatch each): GDN qkv+z, attention q+k+v, MLP gate+up.
    pub fn verify_weights(&self) -> Vec<Vec<QWeight<'a>>> {
        let mut v = vec![vec![self.lm_head]];
        for l in &self.layers {
            match &l.mixer {
                Mixer::Gdn(w) => v.extend([vec![w.qkv, w.z], vec![w.out]]),
                Mixer::Attn(w) => v.extend([vec![w.q, w.k, w.v], vec![w.o]]),
            }
            v.extend([vec![l.mlp.gate, l.mlp.up], vec![l.mlp.down]]);
        }
        v
    }

    /// Build the tile-repacked verify copies (`Kernels::pack_verify`) and make them resident. Q35_NO_QVNAX=1 skips.
    pub fn pack_verify(&self, k: &mut Kernels, dev: &metal_rt::Device) -> Result<Option<metal_rt::Residency>, String> {
        if std::env::var("Q35_NO_QVNAX").is_ok() { return Ok(None); }
        let t0 = std::time::Instant::now();
        let bufs = k.pack_verify(&self.verify_weights())?;
        let res = if std::env::var("BOZEN_NO_RESIDENT").is_err() && !bufs.is_empty() { Some(dev.make_resident(&bufs)?) } else { None };
        if std::env::var("BOZEN_TIMING").is_ok() {
            eprintln!("[verify weights repacked: {:.1} GB in {:.0} ms]", bufs.iter().map(metal_rt::buffer_len).sum::<usize>() as f64 / 1e9, t0.elapsed().as_secs_f64() * 1e3);
        }
        Ok(res)
    }

    pub fn load(st: &'a Store) -> Result<Self, String> {
        let mut layers = Vec::with_capacity(LAYERS);
        for l in 0..LAYERS {
            let pre = format!("language_model.model.layers.{l}");
            let mixer = if is_attn(l) { Mixer::Attn(AttnWeights::load(st, &pre)?) } else { Mixer::Gdn(GdnWeights::load(st, &pre)?) };
            layers.push(Layer { ln1: st.view(&format!("{pre}.input_layernorm.weight"))?, ln2: st.view(&format!("{pre}.post_attention_layernorm.weight"))?,
                                mlp: MlpWeights::load(st, &pre)?, mixer });
        }
        Ok(Self { embed: st.qweight("language_model.model.embed_tokens")?, lm_head: st.qweight("language_model.lm_head")?,
                  norm_w: st.view("language_model.model.norm.weight")?, layers })
    }

    /// Encode one decoder layer: norm -> mixer -> +residual -> norm -> mlp -> +residual.
    pub fn layer(&self, k: &mut Kernels, p: &Pass, li: usize, t: usize, sc: &Scratch, st: &mut SeqState) -> Result<(), String> {
        self.layer_mixer(k, p, li, t, sc, st)?;
        self.layer_mlp(k, p, li, t, sc)
    }

    /// First half of a layer (input norm, mixer, residual) — separate so the profiler can time it alone.
    pub fn layer_mixer(&self, k: &mut Kernels, p: &Pass, li: usize, t: usize, sc: &Scratch, st: &mut SeqState) -> Result<(), String> {
        let l = &self.layers[li];
        // the previous half-layer left its residual in `mix`: fold the add into this norm
        if li == 0 { k.rmsnorm(p, t, H, EPS, v(&sc.hidden), l.ln1, v(&sc.normed))?; }
        else { k.rmsnorm_add(p, t, H, EPS, v(&sc.hidden), v(&sc.mix), l.ln1, v(&sc.normed))?; }
        match &l.mixer {
            Mixer::Gdn(w) => w.forward(k, p, t, v(&sc.normed), &sc.gdn, &mut st.gdn[li - li / ATTN_INTERVAL], v(&sc.mix))?,
            Mixer::Attn(w) => w.forward(k, p, t, v(&sc.normed), &sc.attn, &mut st.kv[li / ATTN_INTERVAL], v(&sc.mix))?,
        }
        Ok(())   // the residual stays pending in `mix`; the caller's next norm folds it in
    }

    /// Second half of a layer (residual + post-attention norm, MLP). Leaves the MLP output in `mix`.
    pub fn layer_mlp(&self, k: &mut Kernels, p: &Pass, li: usize, t: usize, sc: &Scratch) -> Result<(), String> {
        let l = &self.layers[li];
        k.rmsnorm_add(p, t, H, EPS, v(&sc.hidden), v(&sc.mix), l.ln2, v(&sc.normed))?;
        l.mlp.forward(k, p, t, v(&sc.normed), &sc.mlp, v(&sc.mix))
    }

    /// Speculative verify: run `rows` (2..=VERIFY_ROWS) and return the greedy token after each row. The stateful layers
    /// keep a snapshot after every row (except the last) so the caller can `SeqState::rollback`; the final-norm hidden
    /// states of all rows stay in `sc.normed` for the MTP head.
    pub fn forward_verify(&self, k: &mut Kernels, rows: &[u32], sc: &Scratch, st: &mut SeqState) -> Result<Vec<u32>, String> {
        self.forward_verify_ex(k, rows, sc, st, None)
    }

    /// `forward_verify`; with `topk = Some((ids, vals, kk))` the per-row argmax is replaced by `logits_topk` (top-`kk`
    /// candidates per row, [row][64]) and the returned greedy tokens are the top-1 candidates (same tie rule).
    pub fn forward_verify_ex(&self, k: &mut Kernels, rows: &[u32], sc: &Scratch, st: &mut SeqState,
                             topk: Option<(&Buffer, &Buffer, usize)>) -> Result<Vec<u32>, String> {
        let t = rows.len();
        assert!((2..=VERIFY_ROWS).contains(&t));
        unsafe { std::ptr::copy_nonoverlapping(rows.as_ptr(), metal_rt::contents_ptr(&sc.ids) as *mut u32, t) };
        let t0 = std::time::Instant::now();
        let p = k.begin()?;
        self.encode_verify(k, &p, t, sc, st, topk)?;
        if std::env::var("BOZEN_TIMING").map(|v| v == "2").unwrap_or(false) {
            let enc = t0.elapsed();
            let gpu = p.finish_timed()?;
            eprintln!("verify t={t}: encode {:.2} ms, GPU {:.2} ms, wall {:.2} ms", enc.as_secs_f64() * 1e3, gpu * 1e3, t0.elapsed().as_secs_f64() * 1e3);
        } else { p.finish()?; }
        Ok(self.verify_tokens(t, sc, topk.map(|x| x.0)))
    }

    /// Encode a verify pass over the `t` row ids already in `sc.ids` (GPU- or CPU-written) into `p`, without waiting:
    /// per-row snapshots of the stateful layers (for `SeqState::rollback`), final-norm hidden rows left in `sc.normed`,
    /// per-row greedy tokens in `sc.token` or (with `topk`) top-k candidates per row.
    pub fn encode_verify(&self, k: &mut Kernels, p: &Pass, t: usize, sc: &Scratch, st: &mut SeqState,
                         topk: Option<(&Buffer, &Buffer, usize)>) -> Result<(), String> {
        assert!((2..=VERIFY_ROWS).contains(&t));
        st.set_save_mid(t - 1);
        k.embed(p, t, H, &self.embed, v(&sc.ids), v(&sc.hidden))?;
        for li in 0..LAYERS { self.layer(k, p, li, t, sc, st)?; }
        k.rmsnorm_add(p, t, H, EPS, v(&sc.hidden), v(&sc.mix), self.norm_w, v(&sc.normed))?;
        linear(k, p, &self.lm_head, t, v(&sc.normed), v(&sc.logits))?;
        if let Some((ci, cv, kk)) = topk { k.logits_topk(p, t, VOCAB, kk, v(&sc.logits), v(ci), v(cv))?; }
        else { for r in 0..t { k.argmax_bf16(p, VOCAB, View { buf: &sc.logits, offset: r * VOCAB * 2 }, View { buf: &sc.token, offset: r * 4 })?; } }
        st.set_save_mid(0);
        Ok(())
    }

    /// Per-row greedy tokens of a finished verify pass (top-1 candidates when `cand_ids` is given).
    pub fn verify_tokens(&self, t: usize, sc: &Scratch, cand_ids: Option<&Buffer>) -> Vec<u32> {
        if let Some(ci) = cand_ids { return (0..t).map(|r| unsafe { *(metal_rt::contents_ptr(ci) as *const u32).add(r * 64) }).collect(); }
        (0..t).map(|r| unsafe { *(metal_rt::contents_ptr(&sc.token) as *const u32).add(r) }).collect()
    }

    /// Encode `n` consecutive decode steps into ONE command buffer without waiting, so the GPU never waits for the CPU
    /// between tokens (that stall cost 1.4 ms of an 18.8 ms step). Tokens travel GPU-to-GPU through the `ids` ring:
    /// step i reads slot (slot_in + i) % 8 and writes the greedy next token to slot (slot_in + i + 1) % 8.
    pub fn decode_enqueue(&self, k: &mut Kernels, sc: &Scratch, st: &mut SeqState, slot_in: usize, n: usize) -> Result<(), String> {
        assert!(n + 1 <= 8);
        let p = k.begin()?;
        for i in 0..n {
            let (sin, sout) = ((slot_in + i) % 8, (slot_in + i + 1) % 8);
            k.embed(&p, 1, H, &self.embed, View { buf: &sc.ids, offset: sin * 4 }, v(&sc.hidden))?;
            for li in 0..LAYERS { self.layer(k, &p, li, 1, sc, st)?; }
            k.rmsnorm_add(&p, 1, H, EPS, v(&sc.hidden), v(&sc.mix), self.norm_w, v(&sc.normed))?;
            k.qmv(&p, &self.lm_head, 1, v(&sc.normed), v(&sc.logits))?;
            k.argmax_bf16(&p, VOCAB, v(&sc.logits), View { buf: &sc.ids, offset: sout * 4 })?;
        }
        p.finish()?;
        Ok(())
    }

    /// Run `tokens` (continuing `st`); returns the greedy next token. `debug` is called after each layer (each layer then
    /// runs in its own command buffer); the logits of the last position stay in `sc.logits` (bf16).
    pub fn forward(&self, k: &mut Kernels, tokens: &[u32], sc: &Scratch, st: &mut SeqState, mut debug: Option<&mut dyn FnMut(usize, &Scratch)>, want_logits: bool) -> Result<u32, String> {
        let t = tokens.len();
        assert!(t <= sc.max_t && t > 0);
        let t0 = std::time::Instant::now();
        unsafe { std::ptr::copy_nonoverlapping(tokens.as_ptr(), metal_rt::contents_ptr(&sc.ids) as *mut u32, t) };
        let p = k.begin()?;
        k.embed(&p, t, H, &self.embed, v(&sc.ids), v(&sc.hidden))?;
        if let Some(vis) = st.vis.as_ref() {   // vision request: image features replace this chunk's pad embeddings
            let pos0 = st.kv[0].len;
            let (lo, hi) = (vis.abs.partition_point(|&a| a < pos0), vis.abs.partition_point(|&a| a < pos0 + t));
            if hi > lo { k.vision_scatter(&p, hi - lo, H, pos0, View { buf: &vis.feats, offset: lo * H * 2 }, View { buf: &vis.pos, offset: lo * 4 }, v(&sc.hidden))?; }
        }
        let mut pass = Some(p);
        for li in 0..LAYERS {
            let p = match pass.take() { Some(p) => p, None => k.begin()? };
            self.layer(k, &p, li, t, sc, st)?;
            if let Some(cb) = debug.as_deref_mut() { p.finish()?; cb(li, sc); } else { pass = Some(p); }
        }
        let p = match pass.take() { Some(p) => p, None => k.begin()? };
        k.rmsnorm_add(&p, t, H, EPS, v(&sc.hidden), v(&sc.mix), self.norm_w, v(&sc.normed))?;
        if !want_logits { p.finish()?; return Ok(0); }
        let last = View { buf: &sc.normed, offset: (t - 1) * H * 2 };
        k.qmv(&p, &self.lm_head, 1, last, v(&sc.logits))?;
        k.argmax_bf16(&p, VOCAB, v(&sc.logits), v(&sc.token))?;
        let enc = t0.elapsed();
        let gpu = p.finish_timed()?;
        if std::env::var("BOZEN_TIMING").is_ok() {
            eprintln!("t={t}: encode {:.2} ms (of {:.2} ms wall), GPU {:.2} ms", enc.as_secs_f64() * 1e3, t0.elapsed().as_secs_f64() * 1e3, gpu * 1e3);
        }
        Ok(unsafe { *(metal_rt::contents_ptr(&sc.token) as *const u32) })
    }
}
