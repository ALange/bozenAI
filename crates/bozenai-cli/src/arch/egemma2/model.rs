//! EmbeddingGemma 2 text tower: bidirectional Gemma encoder (sliding / full attention layers, GELU-gated MLP, per-layer inputs)
//! followed by a final norm, a 768-wide projection, mean pooling and L2 normalisation.
use crate::Store;
use kernels::egemma2::{AttnGeom, Kernels, QGemmCfg};
use kernels::{Pass, QWeight, View};
use metal_rt::{Buffer, Device};
use serde_json::Value;

/// Activation row padding required by the tensor-op GEMM tile height.
pub const PAD: usize = 256;
const QGEMM_MIN_ROWS: usize = 32;

#[derive(Clone, Debug)]
pub struct LayerGeom { pub geom: AttnGeom, pub sliding: bool, pub theta: f32 }

#[derive(Clone, Debug)]
pub struct TextDims {
    pub vocab: usize, pub hidden: usize, pub inter: usize, pub layers: usize, pub ple_width: usize, pub out_dim: usize,
    pub eps: f32, pub window: usize, pub pad_id: u32, pub kinds: Vec<LayerGeom>,
}

impl TextDims {
    pub fn from_config(c: &Value) -> Result<Self, String> {
        let t = &c["text_config"];
        let u = |k: &str| t[k].as_u64().map(|x| x as usize).ok_or(format!("text_config.{k} missing"));
        let layers = u("num_hidden_layers")?;
        let mut types: Vec<String> = t["layer_types"].as_array().map(|a| a.iter().map(|x| x.as_str().unwrap_or("").to_string()).collect())
            .unwrap_or_else(|| (0..layers).map(|i| if (i + 1) % 6 == 0 { "full_attention".into() } else { "sliding_attention".into() }).collect());
        if types.len() != layers { return Err("layer_types must have one entry per layer".into()); }
        *types.last_mut().unwrap() = "full_attention".into();   // the reference forces the last layer to full attention
        let over = |i: usize| t["per_layer_config"].get(format!("{i:02}"));
        let mut kinds = Vec::new();
        for (i, ty) in types.iter().enumerate() {
            let o = over(i);
            let g = |k: &str, d: usize| o.and_then(|o| o[k].as_u64()).map(|x| x as usize).unwrap_or(d);
            let geom = AttnGeom { nh: g("num_attention_heads", u("num_attention_heads")?), nkv: g("num_key_value_heads", u("num_key_value_heads")?), hd: g("head_dim", u("head_dim")?) };
            if geom.nh % geom.nkv != 0 || geom.hd % 64 != 0 { return Err(format!("layer {i}: unsupported attention geometry {geom:?}")); }
            let theta = t["rope_parameters"][ty.as_str()]["rope_theta"].as_f64().unwrap_or(10000.0) as f32;
            kinds.push(LayerGeom { geom, sliding: ty == "sliding_attention", theta });
        }
        let d = Self { vocab: u("vocab_size")?, hidden: u("hidden_size")?, inter: u("intermediate_size")?, layers, ple_width: u("hidden_size_per_layer_input")?,
                       out_dim: u("embedding_dim")?, eps: t["rms_norm_eps"].as_f64().unwrap_or(1e-6) as f32, window: u("sliding_window")?,
                       pad_id: t["pad_token_id"].as_u64().unwrap_or(0) as u32, kinds };
        if d.hidden % 64 != 0 || d.inter % 64 != 0 || d.out_dim > 1024 || d.ple_width == 0 { return Err("unsupported text_config geometry".into()); }
        Ok(d)
    }
}

pub struct Layer<'a> {
    pub in_ln: View<'a>, pub post_attn_ln: View<'a>, pub pre_ff_ln: View<'a>, pub post_ff_ln: View<'a>,
    pub q: QWeight<'a>, pub k: QWeight<'a>, pub v: QWeight<'a>, pub o: QWeight<'a>, pub q_norm: View<'a>, pub k_norm: View<'a>,
    pub gate: QWeight<'a>, pub up: QWeight<'a>, pub down: QWeight<'a>,
    pub ple_gate: QWeight<'a>, pub ple_proj: QWeight<'a>, pub ple_norm: View<'a>, pub scalar: View<'a>,
}

pub struct TextModel<'a> {
    pub d: TextDims, pub embed: QWeight<'a>, pub layers: Vec<Layer<'a>>,
    pub ple_in: QWeight<'a>, pub ple_in_norm: View<'a>, pub final_norm: View<'a>, pub out_proj: QWeight<'a>,
}

fn bf16r(x: f32) -> f32 { f32::from_bits((weights::mlx_quant::bf16(x) as u32) << 16) }

impl<'a> TextModel<'a> {
    pub fn load(st: &'a Store, d: TextDims) -> Result<Self, String> {
        let lm = "language_model";
        let mut layers = Vec::new();
        for (i, kd) in d.kinds.iter().enumerate() {
            let p = format!("{lm}.layers.{i}");
            let q = |n: &str| st.qweight(&format!("{p}.{n}"));
            let v = |n: &str| st.view(&format!("{p}.{n}"));
            let l = Layer {
                in_ln: v("input_layernorm.weight")?, post_attn_ln: v("post_attention_layernorm.weight")?, pre_ff_ln: v("pre_feedforward_layernorm.weight")?, post_ff_ln: v("post_feedforward_layernorm.weight")?,
                q: q("self_attn.q_proj")?, k: q("self_attn.k_proj")?, v: q("self_attn.v_proj")?, o: q("self_attn.o_proj")?, q_norm: v("self_attn.q_norm.weight")?, k_norm: v("self_attn.k_norm.weight")?,
                gate: q("mlp.gate_proj")?, up: q("mlp.up_proj")?, down: q("mlp.down_proj")?,
                ple_gate: q("ple_block.per_layer_input_gate")?, ple_proj: q("ple_block.per_layer_projection")?, ple_norm: v("ple_block.post_per_layer_input_norm.weight")?, scalar: v("layer_scalar")?,
            };
            let g = kd.geom;
            if l.q.n != g.nh * g.hd || l.k.n != g.nkv * g.hd || l.v.n != g.nkv * g.hd || l.o.k != g.nh * g.hd || l.o.n != d.hidden || l.gate.n != d.inter || l.down.k != d.inter {
                return Err(format!("layer {i}: tensor shapes do not match the config ({g:?})"));
            }
            layers.push(l);
        }
        let embed = st.qweight(&format!("{lm}.embed_tokens"))?;
        if embed.n != d.vocab || embed.k != d.hidden { return Err(format!("embed_tokens is {}x{}, expected {}x{}", embed.n, embed.k, d.vocab, d.hidden)); }
        let ple_in = st.qweight(&format!("{lm}.ple.per_layer_model_projection"))?;
        if ple_in.n != d.layers * d.ple_width { return Err("per_layer_model_projection has the wrong width".into()); }
        let out_proj = st.qweight(&format!("{lm}.embedding_projection"))?;
        if out_proj.n != d.out_dim { return Err("embedding_projection has the wrong width".into()); }
        Ok(Self { embed, layers, ple_in, ple_in_norm: st.view(&format!("{lm}.ple.per_layer_projection_norm.weight"))?, final_norm: st.view(&format!("{lm}.norm.weight"))?, out_proj, d })
    }

    /// Scale applied to the token embeddings: sqrt(hidden) as a bf16 value.
    pub fn embed_scale(&self) -> f32 { bf16r((self.d.hidden as f32).sqrt()) }
}

/// Activation buffers for up to `cap` rows.
pub struct Scratch {
    pub cap: usize, pub ids: Buffer, pub x: Buffer, pub nrm: Buffer, pub q: Buffer, pub k: Buffer, pub v: Buffer, pub attn: Buffer, pub o: Buffer,
    pub gate: Buffer, pub up: Buffer, pub act: Buffer, pub ple: Buffer, pub pg: Buffer, pub out: Buffer,
    /// head-major q / k / v after the norm + RoPE prep: [heads][hcap][head_dim]
    pub qh: Buffer, pub kh: Buffer, pub vh: Buffer, pub hcap: usize,
    /// per packed token (start, end) of its segment (u32 pairs); per segment its first row, plus the end (u32 [nseg + 1])
    pub seg: Buffer, pub starts: Buffer, pub max_segs: usize,
}
pub const MAX_SEGS: usize = 256;
impl Scratch {
    pub fn new(dev: &Device, d: &TextDims, cap: usize) -> Result<Self, String> {
        let r = cap.div_ceil(PAD) * PAD;
        let qmax = d.kinds.iter().map(|k| k.geom.nh * k.geom.hd).max().unwrap();
        let kmax = d.kinds.iter().map(|k| k.geom.nkv * k.geom.hd).max().unwrap();
        let a = |n: usize| dev.alloc(n * 2);
        let hcap = r + 64;   // rows per head: padded so the flash kernel's key tiles stay inside the buffer
        let z = |n: usize| -> Result<Buffer, String> { let b = dev.alloc(n * 2)?; unsafe { std::ptr::write_bytes(metal_rt::contents_ptr(&b), 0, n * 2) }; Ok(b) };
        let nhmax = d.kinds.iter().map(|k| k.geom.nh).max().unwrap();
        let nkvmax = d.kinds.iter().map(|k| k.geom.nkv).max().unwrap();
        let hdmax = d.kinds.iter().map(|k| k.geom.hd).max().unwrap();
        Ok(Self { cap, ids: dev.alloc(r * 4)?, x: a(r * d.hidden)?, nrm: a(r * d.hidden)?, q: a(r * qmax)?, k: a(r * kmax)?, v: a(r * kmax)?, attn: a(r * qmax)?, o: a(r * d.hidden.max(d.out_dim))?,
                  gate: a(r * d.inter)?, up: a(r * d.inter)?, act: a(r * d.inter.max(d.ple_width))?, ple: a(r * d.layers * d.ple_width)?, pg: a(r * d.ple_width)?, out: dev.alloc(MAX_SEGS * 1024 * 4)?,
                  qh: z(nhmax * hcap * hdmax)?, kh: z(nkvmax * hcap * hdmax)?, vh: z(nkvmax * hcap * hdmax)?, hcap,
                  seg: dev.alloc(r * 8)?, starts: dev.alloc((MAX_SEGS + 1) * 4)?, max_segs: MAX_SEGS })
    }
}

fn vw(b: &Buffer) -> View<'_> { View::new(b) }

/// Quantized linear: tensor-unit GEMM for batches of rows, matvec otherwise.
pub fn linear(k: &mut Kernels, p: &Pass, w: &QWeight, t: usize, x: View, y: View) -> Result<(), String> {
    if t >= QGEMM_MIN_ROWS && w.n % 64 == 0 {
        let bk = if w.k % 128 == 0 { 128 } else if w.k % 64 == 0 { 64 } else { 0 };
        if bk > 0 { return k.qgemm(p, QGemmCfg { bm: 128, bn: 64, bk, sg: 8 }, w, t, x, y); }
    }
    k.qmv(p, w, t, x, y)
}

impl TextModel<'_> {
    /// Per-layer inputs of `t` embedded rows already in `sc.x`: sc.ple[t, layers, width].
    pub fn per_layer_inputs(&self, k: &mut Kernels, p: &Pass, t: usize, sc: &Scratch) -> Result<(), String> {
        let d = &self.d;
        linear(k, p, &self.ple_in, t, vw(&sc.x), vw(&sc.ple))?;
        k.scale_bf16(p, t * d.layers * d.ple_width, bf16r((d.hidden as f32).powf(-0.5)), vw(&sc.ple))?;
        k.rmsnorm(p, t, d.layers * d.ple_width, d.ple_width, d.eps, vw(&sc.ple), self.ple_in_norm, vw(&sc.ple))
    }

    /// One encoder layer over `t` rows of `sc.x` (in place).
    pub fn layer(&self, k: &mut Kernels, p: &Pass, li: usize, t: usize, sc: &Scratch) -> Result<(), String> {
        let (d, l, kd) = (&self.d, &self.layers[li], &self.d.kinds[li]);
        let g = kd.geom;
        let (x, nrm, o) = (vw(&sc.x), vw(&sc.nrm), vw(&sc.o));
        k.rmsnorm(p, t, d.hidden, d.hidden, d.eps, x, l.in_ln, nrm)?;
        p.concurrent("qkv");
        linear(k, p, &l.q, t, nrm, vw(&sc.q))?;
        linear(k, p, &l.k, t, nrm, vw(&sc.k))?;
        linear(k, p, &l.v, t, nrm, vw(&sc.v))?;
        p.barrier(); p.set_auto_barrier(true);
        k.qkv_prep(p, t, g, sc.hcap, kd.theta, d.eps, vw(&sc.q), vw(&sc.k), vw(&sc.v), l.q_norm, l.k_norm, vw(&sc.qh), vw(&sc.kh), vw(&sc.vh), vw(&sc.seg))?;
        k.attn_bidir(p, t, g, sc.hcap, if kd.sliding { d.window } else { 0 }, vw(&sc.qh), vw(&sc.kh), vw(&sc.vh), vw(&sc.attn), vw(&sc.seg))?;
        linear(k, p, &l.o, t, vw(&sc.attn), o)?;
        k.rmsnorm_add(p, t, d.hidden, d.eps, x, o, l.post_attn_ln, None)?;
        k.rmsnorm(p, t, d.hidden, d.hidden, d.eps, x, l.pre_ff_ln, nrm)?;
        p.concurrent("gateup");
        linear(k, p, &l.gate, t, nrm, vw(&sc.gate))?;
        linear(k, p, &l.up, t, nrm, vw(&sc.up))?;
        p.barrier(); p.set_auto_barrier(true);
        k.gelu_mul(p, t * d.inter, vw(&sc.gate), vw(&sc.up), vw(&sc.act))?;
        linear(k, p, &l.down, t, vw(&sc.act), o)?;
        k.rmsnorm_add(p, t, d.hidden, d.eps, x, o, l.post_ff_ln, None)?;
        // per-layer input block
        linear(k, p, &l.ple_gate, t, x, vw(&sc.pg))?;
        k.ple_gate(p, t, d.ple_width, d.layers * d.ple_width, li * d.ple_width, vw(&sc.pg), vw(&sc.ple), vw(&sc.act))?;
        linear(k, p, &l.ple_proj, t, vw(&sc.act), o)?;
        k.rmsnorm_add(p, t, d.hidden, d.eps, x, o, l.ple_norm, Some(l.scalar))
    }

    /// Final norm, projection, mean pooling per segment and L2 normalisation of `t` rows of `sc.x` -> sc.out (fp32 [nseg, out_dim]).
    pub fn finish(&self, k: &mut Kernels, p: &Pass, t: usize, nseg: usize, sc: &Scratch) -> Result<(), String> {
        let d = &self.d;
        k.rmsnorm(p, t, d.hidden, d.hidden, d.eps, vw(&sc.x), self.final_norm, vw(&sc.nrm))?;
        linear(k, p, &self.out_proj, t, vw(&sc.nrm), vw(&sc.o))?;
        k.pool_l2(p, nseg, d.out_dim, vw(&sc.o), vw(&sc.starts), vw(&sc.out))
    }
}

impl Scratch {
    /// Describe the packed segments (their lengths, in order) to the kernels.
    pub fn set_segments(&self, lens: &[usize]) {
        assert!(lens.len() <= self.max_segs);
        let seg = metal_rt::contents_ptr(&self.seg) as *mut u32;
        let st = metal_rt::contents_ptr(&self.starts) as *mut u32;
        let mut at = 0usize;
        for (i, &l) in lens.iter().enumerate() {
            unsafe { *st.add(i) = at as u32; for j in 0..l { *seg.add(2 * (at + j)) = at as u32; *seg.add(2 * (at + j) + 1) = (at + l) as u32; } }
            at += l;
        }
        unsafe { *st.add(lens.len()) = at as u32; }
    }
}
