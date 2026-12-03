use super::*;

/// EmbeddingGemma 2 kernel set (text tower; the vision and audio towers join this namespace). Own sources, own pipeline namespace.
pub struct Srcs { pub ns: &'static str, qmv: &'static str, qgemm: &'static str, ops: &'static str, attn: &'static str, vit: &'static str, audio: &'static str }
pub static SINGLE: Srcs = Srcs {
    ns: "egemma2",
    qmv: include_str!("msl/qmv.metal"),
    qgemm: include_str!("msl/qgemm.metal"),
    ops: include_str!("msl/ops.metal"),
    attn: include_str!("msl/attn.metal"),
    vit: include_str!("msl/vit.metal"),
    audio: include_str!("msl/audio.metal"),
};

/// qmv launch geometry: `rt` output rows per threadgroup, `nsg` simdgroups splitting K.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QmvCfg { pub rt: usize, pub nsg: usize }
pub fn default_qmv_cfg(n: usize, k: usize) -> QmvCfg {
    let mut nsg = if n >= 8192 { 2 } else if n >= 1024 { 4 } else { 8 };
    let cap = (k / 512).max(1);
    while nsg > cap { nsg /= 2; }
    QmvCfg { rt: if nsg == 1 { 2 } else { 1 }, nsg }
}

#[derive(Clone, Copy, Debug)]
pub struct QGemmCfg { pub bm: usize, pub bn: usize, pub bk: usize, pub sg: usize }

/// Attention geometry of one layer kind (compiled into the attention / prep kernels).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AttnGeom { pub nh: usize, pub nkv: usize, pub hd: usize }

pub struct Kernels { pub dev: Device, s: &'static Srcs, cache: HashMap<String, Pipeline> }

impl Kernels {
    pub fn new(dev: Device) -> Self { Self { dev, s: &SINGLE, cache: HashMap::new() } }
    fn pso(&mut self, key: &str, src: &str, func: &str) -> Result<Pipeline, String> { pipeline(&self.dev, &mut self.cache, format!("{}/{key}", self.s.ns), src, func) }
    pub fn begin(&self) -> Result<Pass, String> { super::begin(&self.dev) }

    /// y[m,n] = x[m,:] . dequant(W[n,:])  (bf16 in/out, fp32 accumulate); matvec form, any m
    pub fn qmv(&mut self, p: &Pass, wt: &QWeight, m: usize, x: View, y: View) -> Result<(), String> {
        let cfg = default_qmv_cfg(wt.n, wt.k);
        let (bits, gs, n, k) = (wt.bits, wt.group_size, wt.n, wt.k);
        assert!(bits == 4 || bits == 6 || bits == 8, "bits {bits}");
        assert!(k % 16 == 0 && k % gs as usize == 0);
        let src = format!("#define BITS {bits}\n#define GS {gs}\n#define RT {}\n#define NSG {}\n#define MT 1\n{}", cfg.rt, cfg.nsg, self.s.qmv);
        let pso = self.pso(&format!("qmv_{bits}_{gs}_{}_{}", cfg.rt, cfg.nsg), &src, "qmv")?;
        p.enc.setComputePipelineState(&pso);
        set_wview(p, wt, 1); set_view(p, x, 0); set_view(p, wt.scales, 2); set_view(p, wt.biases, 3); set_view(p, y, 4);
        set_u32(p, n as u32, 5); set_u32(p, k as u32, 6); set_u32(p, (wt.w.offset as u32 & 3) * 8, 7);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(n.div_ceil(cfg.rt), m), size(cfg.nsg * 32, 1));
        Ok(())
    }

    /// Tensor-unit GEMM: y[m,n] = x[m,:] . dequant(W[n,:]). Requires n % bn == 0 and k % bk == 0; activation / output rows padded to `bm`.
    pub fn qgemm(&mut self, p: &Pass, cfg: QGemmCfg, wt: &QWeight, m: usize, x: View, y: View) -> Result<(), String> {
        let (bits, gs, n, k) = (wt.bits, wt.group_size, wt.n, wt.k);
        assert!(bits == 4 || bits == 6 || bits == 8);
        assert!(n % cfg.bn == 0 && k % cfg.bk == 0 && cfg.bk % 32 == 0 && gs as usize % 32 == 0);
        let src = format!("#define BITS {bits}\n#define GS {gs}\n#define BM {}\n#define BN {}\n#define BK {}\n#define SG {}\n{}", cfg.bm, cfg.bn, cfg.bk, cfg.sg, self.s.qgemm);
        let pso = self.pso(&format!("qgemm_{bits}_{gs}_{}_{}_{}_{}", cfg.bm, cfg.bn, cfg.bk, cfg.sg), &src, "qgemm")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, x, 0); set_wview(p, wt, 1); set_view(p, wt.scales, 2); set_view(p, wt.biases, 3); set_view(p, y, 4);
        set_u32(p, m as u32, 5); set_u32(p, n as u32, 6); set_u32(p, k as u32, 7); set_u32(p, (wt.w.offset as u32 & 3) * 8, 8);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(n / cfg.bn, m.div_ceil(cfg.bm)), size(cfg.sg * 32, 1));
        Ok(())
    }

    /// Quantized linear: tensor-unit GEMM for batches of rows (activation rows padded to 128), matvec otherwise.
    pub fn qgemm_any(&mut self, p: &Pass, w: &QWeight, m: usize, x: View, y: View) -> Result<(), String> {
        if m >= 32 && w.n % 64 == 0 {
            let bk = if w.k % 128 == 0 { 128 } else if w.k % 64 == 0 { 64 } else { 0 };
            if bk > 0 { return self.qgemm(p, QGemmCfg { bm: 128, bn: 64, bk, sg: 8 }, w, m, x, y); }
        }
        self.qmv(p, w, m, x, y)
    }

    /// 8-bit embedding gather scaled by `scale` (already rounded to bf16): out[t, :] = bf16(bf16(W[ids[t]]) * scale).
    pub fn embed_scaled(&mut self, p: &Pass, t: usize, h: usize, wt: &QWeight, scale: f32, ids: View, out: View) -> Result<(), String> {
        assert!(wt.bits == 8 && h % 4 == 0);
        let src = format!("#define GS {}\n{}", wt.group_size, self.s.ops);
        let pso = self.pso(&format!("embed_scaled_{}", wt.group_size), &src, "embed_scaled")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, ids, 0); set_wview(p, wt, 1); set_view(p, wt.scales, 2); set_view(p, wt.biases, 3); set_view(p, out, 4);
        set_u32(p, h as u32, 5); set_u32(p, (wt.w.offset as u32 & 3) * 8, 6); set_f32(p, scale, 7);
        p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(h / 4, t), size(64, 1));
        Ok(())
    }

    /// y = rmsnorm(x) * w over groups of `group` elements of each length-`d` row (w of length `group`, shared by the groups).
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm(&mut self, p: &Pass, m: usize, d: usize, group: usize, eps: f32, x: View, w: View, y: View) -> Result<(), String> {
        assert!(d % group == 0);
        let pso = self.pso("rmsnorm_w", self.s.ops, "rmsnorm_w")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, x, 0); set_view(p, w, 1); set_view(p, y, 2); set_u32(p, d as u32, 3); set_u32(p, group as u32, 4); set_f32(p, eps, 5);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(d / group, m), size(256, 1));
        Ok(())
    }

    /// x = x + rmsnorm(b) * w (in place), then x *= scalar[0] when `scalar` is given.
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_add(&mut self, p: &Pass, m: usize, d: usize, eps: f32, x: View, b: View, w: View, scalar: Option<View>) -> Result<(), String> {
        let (key, src) = if scalar.is_some() { ("rmsnorm_add_s", format!("#define SCALE\n{}", self.s.ops)) } else { ("rmsnorm_add", self.s.ops.to_string()) };
        let pso = self.pso(key, &src, "rmsnorm_add")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, x, 0); set_view(p, b, 1); set_view(p, w, 2); set_u32(p, d as u32, 3); set_f32(p, eps, 4); set_view(p, scalar.unwrap_or(w), 5);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(1, m), size(256, 1));
        Ok(())
    }

    fn geom_defs(g: AttnGeom) -> String { format!("#define GEOM\n#define NH {}\n#define NKV {}\n#define HD {}\n", g.nh, g.nkv, g.hd) }

    /// q/k norm + RoPE and v norm: token-major projections q,k,v -> head-major qo,ko,vo (`cap` rows per head).
    #[allow(clippy::too_many_arguments)]
    pub fn qkv_prep(&mut self, p: &Pass, t: usize, g: AttnGeom, cap: usize, theta: f32, eps: f32, q: View, k: View, v: View, qw: View, kw: View, qo: View, ko: View, vo: View, seg: View) -> Result<(), String> {
        let src = format!("{}{}", Self::geom_defs(g), self.s.ops);
        let pso = self.pso(&format!("qkv_prep_{}_{}_{}", g.nh, g.nkv, g.hd), &src, "qkv_prep")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, q, 0); set_view(p, k, 1); set_view(p, v, 2); set_view(p, qw, 3); set_view(p, kw, 4); set_f32(p, theta, 5); set_f32(p, eps, 6);
        set_view(p, qo, 7); set_view(p, ko, 8); set_view(p, vo, 9); set_u32(p, cap as u32, 10); set_view(p, seg, 11);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(g.nh + 2 * g.nkv, t), size(32, 1));
        Ok(())
    }

    /// Bidirectional attention over `t` packed tokens (head-major q/k/v with `cap` rows per head -> token-major `out`). `seg[i]` = (start, end)
    /// of the segment token i belongs to; attention never crosses segments. `win` = 0 for full attention, else the sliding half-window.
    /// Tensor-unit flash kernel.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_bidir(&mut self, p: &Pass, t: usize, g: AttnGeom, cap: usize, win: usize, q: View, k: View, v: View, out: View, seg: View) -> Result<(), String> {
        let (bq, bkv, sg) = if g.hd >= 512 { (32, 64, 8) } else { (64, 64, 8) };
        let src = format!("{}#define BQ {bq}\n#define BKV {bkv}\n#define SG {sg}\n{}", Self::geom_defs(g), self.s.attn);
        let pso = self.pso(&format!("attn_flash_{}_{}_{}_{bq}_{bkv}_{sg}", g.nh, g.nkv, g.hd), &src, "attn_flash_bidir")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, q, 0); set_view(p, k, 1); set_view(p, v, 2); set_view(p, out, 3); set_u32(p, t as u32, 4); set_u32(p, cap as u32, 5); set_u32(p, win as u32, 6);
        set_f32(p, std::f32::consts::LOG2_E, 7); set_view(p, seg, 8);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(t.div_ceil(bq), g.nh), size(sg * 32, 1));
        Ok(())
    }

    pub fn gelu_mul(&mut self, p: &Pass, n: usize, gate: View, up: View, out: View) -> Result<(), String> {
        let pso = self.pso("gelu_mul", self.s.ops, "gelu_mul")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, gate, 0); set_view(p, up, 1); set_view(p, out, 2); set_u32(p, n as u32, 3);
        p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(n, 1), size(256, 1));
        Ok(())
    }

    /// out[t, j] = gelu(g[t, j]) * pli[t * pstride + poff + j]
    #[allow(clippy::too_many_arguments)]
    pub fn ple_gate(&mut self, p: &Pass, t: usize, w: usize, pstride: usize, poff: usize, g: View, pli: View, out: View) -> Result<(), String> {
        let pso = self.pso("ple_gate", self.s.ops, "ple_gate")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, g, 0); set_view(p, pli, 1); set_view(p, out, 2); set_u32(p, w as u32, 3); set_u32(p, pstride as u32, 4); set_u32(p, poff as u32, 5);
        p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(w, t), size(64, 1));
        Ok(())
    }

    pub fn scale_bf16(&mut self, p: &Pass, n: usize, c: f32, x: View) -> Result<(), String> {
        let pso = self.pso("scale_bf16", self.s.ops, "scale_bf16")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, x, 0); set_f32(p, c, 1); set_u32(p, n as u32, 2);
        p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(n, 1), size(256, 1));
        Ok(())
    }

    /// Mean over the rows of each of `nseg` segments of x[*, d] (segment s = rows starts[s]..starts[s+1]) and L2 normalisation -> fp32 out[nseg, d].
    pub fn pool_l2(&mut self, p: &Pass, nseg: usize, d: usize, x: View, starts: View, out: View) -> Result<(), String> {
        assert!(d <= 1024);
        let pso = self.pso("pool_l2", self.s.ops, "pool_l2")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, x, 0); set_view(p, out, 1); set_view(p, starts, 2); set_u32(p, d as u32, 3);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(nseg, 1), size(256, 1));
        Ok(())
    }
}

// ---- vision tower ----
impl Kernels {
    /// Dense bf16 GEMM on the tensor units: C[m,n] = A[m,:] . W[n,:] (W is [n, k] row-major bf16). Requires n % 64 == 0, k % 64 == 0; A rows padded to 128.
    pub fn gemm_bf16(&mut self, p: &Pass, m: usize, n: usize, k: usize, a: View, w: View, c: View) -> Result<(), String> {
        assert!(n % 64 == 0 && k % 64 == 0, "gemm_bf16 {n}x{k}");
        let bk = if k % 128 == 0 { 128 } else { 64 };
        let (bm, bn, sg) = (128, 64, 8);
        let src = format!("#define GEMM\n#define BM {bm}\n#define BN {bn}\n#define BK {bk}\n#define SG {sg}\n{}", self.s.vit);
        let pso = self.pso(&format!("gemm_bf16_{bk}"), &src, "gemm_bf16")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, a, 0); set_view(p, w, 1); set_view(p, c, 2); set_u32(p, m as u32, 3); set_u32(p, n as u32, 4); set_u32(p, k as u32, 5);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(n / bn, m.div_ceil(bm)), size(sg * 32, 1));
        Ok(())
    }

    /// h[t,:] += tab[0][x_t] + tab[1][y_t] (position embeddings of the patches; `pos` = int2 per patch).
    pub fn vit_pos_add(&mut self, p: &Pass, t: usize, d: usize, tabn: usize, h: View, tab: View, pos: View) -> Result<(), String> {
        let pso = self.pso("vit_pos_add", self.s.vit, "vit_pos_add")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, h, 0); set_view(p, tab, 1); set_view(p, pos, 2); set_u32(p, d as u32, 3); set_u32(p, tabn as u32, 4);
        p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(d, t), size(64, 1));
        Ok(())
    }

    /// Vision q/k/v prep: norms + 2-D RoPE, token-major -> head-major (see `vit_prep`).
    #[allow(clippy::too_many_arguments)]
    pub fn vit_prep(&mut self, p: &Pass, t: usize, nh: usize, hd: usize, cap: usize, eps: f32, base: f32, q: View, k: View, v: View, qw: View, kw: View, pos: View, qo: View, ko: View, vo: View) -> Result<(), String> {
        let src = format!("#define GEOM\n#define NH {nh}\n#define HD {hd}\n{}", self.s.vit);
        let pso = self.pso(&format!("vit_prep_{nh}_{hd}"), &src, "vit_prep")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, q, 0); set_view(p, k, 1); set_view(p, v, 2); set_view(p, qw, 3); set_view(p, kw, 4); set_view(p, pos, 5); set_f32(p, eps, 6); set_f32(p, base, 7);
        set_view(p, qo, 8); set_view(p, ko, 9); set_view(p, vo, 10); set_u32(p, cap as u32, 11);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(3 * nh, t), size(32, 1));
        Ok(())
    }

    /// y = rmsnorm(x) without a scale weight (rows of length d).
    pub fn rmsnorm_nw(&mut self, p: &Pass, m: usize, d: usize, eps: f32, x: View, y: View) -> Result<(), String> {
        let pso = self.pso("rmsnorm_nw", self.s.vit, "rmsnorm_nw")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, x, 0); set_view(p, y, 1); set_u32(p, d as u32, 2); set_f32(p, eps, 3);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(m, 1), size(256, 1));
        Ok(())
    }

    /// 3x3 average pooling of a (ph x pw) patch grid -> (ph/3 * pw/3) tokens, scaled by `scale`.
    #[allow(clippy::too_many_arguments)]
    pub fn vit_pool(&mut self, p: &Pass, ph: usize, pw: usize, d: usize, scale: f32, x: View, out: View) -> Result<(), String> {
        let pso = self.pso("vit_pool", self.s.vit, "vit_pool")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, x, 0); set_view(p, out, 1); set_u32(p, pw as u32, 2); set_u32(p, d as u32, 3); set_f32(p, scale, 4);
        p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(d, (ph / 3) * (pw / 3)), size(64, 1));
        Ok(())
    }

    /// dst[pos[i], :] = src[i, :] for n rows of length d.
    pub fn scatter_rows(&mut self, p: &Pass, n: usize, d: usize, src: View, pos: View, dst: View) -> Result<(), String> {
        let pso = self.pso("scatter_rows", self.s.vit, "scatter_rows")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, src, 0); set_view(p, pos, 1); set_view(p, dst, 2); set_u32(p, d as u32, 3);
        p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(d, n), size(64, 1));
        Ok(())
    }
}

// ---- audio tower (fp32 activations) ----
/// The four scalar bf16 clip bounds of a ClippableLinear.
#[derive(Clone, Copy)]
pub struct ClipViews<'a> { pub in_min: View<'a>, pub in_max: View<'a>, pub out_min: View<'a>, pub out_max: View<'a> }

impl Kernels {
    /// fp32 activations x bf16 weights: C[m,n] = clip_out(clip_in(A[m,:]) . W[n,:] + bias). n % 64 == 0, k % 32 == 0.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_f32(&mut self, p: &Pass, m: usize, n: usize, k: usize, a: View, w: View, bias: Option<View>, clip: Option<ClipViews>, c: View) -> Result<(), String> {
        assert!(n % 64 == 0 && k % 32 == 0, "gemm_f32 {n}x{k}");
        let defs = format!("#define GEMM\n{}{}", if bias.is_some() { "#define BIAS\n" } else { "" }, if clip.is_some() { "#define CLIP\n" } else { "" });
        let pso = self.pso(&format!("gemm_f32_{}{}", bias.is_some() as u8, clip.is_some() as u8), &format!("{defs}{}", self.s.audio), "gemm_f32")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, a, 0); set_view(p, w, 1); set_view(p, c, 2); set_u32(p, m as u32, 3); set_u32(p, n as u32, 4); set_u32(p, k as u32, 5);
        let z = w;
        set_view(p, bias.unwrap_or(z), 6);
        let cl = clip.unwrap_or(ClipViews { in_min: z, in_max: z, out_min: z, out_max: z });
        set_view(p, cl.in_min, 7); set_view(p, cl.in_max, 8); set_view(p, cl.out_min, 9); set_view(p, cl.out_max, 10);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(n / 64, m.div_ceil(64)), size(128, 1));
        Ok(())
    }

    pub fn rmsnorm_f32(&mut self, p: &Pass, m: usize, d: usize, eps: f32, x: View, w: Option<View>, y: View) -> Result<(), String> {
        let (key, src) = if w.is_some() { ("rmsnorm_f32_w", format!("#define HAS_W\n{}", self.s.audio)) } else { ("rmsnorm_f32", self.s.audio.to_string()) };
        let pso = self.pso(key, &src, "rmsnorm_f32")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, x, 0); set_view(p, w.unwrap_or(x), 1); set_view(p, y, 2); set_u32(p, d as u32, 3); set_f32(p, eps, 4);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(m, 1), size(256, 1));
        Ok(())
    }

    /// res += a * x
    pub fn axpy_f32(&mut self, p: &Pass, n: usize, a: f32, res: View, x: View) -> Result<(), String> {
        let pso = self.pso("axpy_f32", self.s.audio, "axpy_f32")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, res, 0); set_view(p, x, 1); set_f32(p, a, 2); set_u32(p, n as u32, 3);
        p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(n, 1), size(256, 1));
        Ok(())
    }
    pub fn silu_f32(&mut self, p: &Pass, n: usize, x: View) -> Result<(), String> {
        let pso = self.pso("silu_f32", self.s.audio, "silu_f32")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, x, 0); set_u32(p, n as u32, 1);
        p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(n, 1), size(256, 1));
        Ok(())
    }
    pub fn glu_f32(&mut self, p: &Pass, t: usize, d: usize, x: View, y: View) -> Result<(), String> {
        let pso = self.pso("glu_f32", self.s.audio, "glu_f32")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, x, 0); set_view(p, y, 1); set_u32(p, d as u32, 2);
        p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(d, t), size(64, 1));
        Ok(())
    }
    pub fn mask_rows(&mut self, p: &Pass, t: usize, d: usize, x: View, invalid: View) -> Result<(), String> {
        let pso = self.pso("mask_rows", self.s.audio, "mask_rows")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, x, 0); set_view(p, invalid, 1); set_u32(p, d as u32, 2);
        p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(d, t), size(64, 1));
        Ok(())
    }
    pub fn dwconv_f32(&mut self, p: &Pass, t: usize, c: usize, ks: usize, x: View, w: View, y: View) -> Result<(), String> {
        let pso = self.pso("dwconv_f32", self.s.audio, "dwconv_f32")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, x, 0); set_view(p, w, 1); set_view(p, y, 2); set_u32(p, c as u32, 3); set_u32(p, ks as u32, 4);
        p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(c, t), size(64, 1));
        Ok(())
    }
    /// SSCP convolution (3x3, stride 2, pad 1) + LayerNorm over channels + ReLU. x [t, f, ci] -> y [t1, f1, co]; rows with invalid[t] read as zero.
    #[allow(clippy::too_many_arguments)]
    pub fn sscp_block(&mut self, p: &Pass, t: usize, f: usize, ci: usize, co: usize, eps: f32, x: View, w: View, norm_w: View, invalid: View, y: View) -> Result<(usize, usize), String> {
        let (t1, f1) = ((t + 2 - 3) / 2 + 1, (f + 2 - 3) / 2 + 1);
        let src = format!("#define CONV\n#define CI {ci}\n#define CO {co}\n{}", self.s.audio);
        let pso = self.pso(&format!("sscp_conv_{ci}_{co}"), &src, "sscp_conv")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, x, 0); set_view(p, w, 1); set_view(p, y, 2); set_view(p, invalid, 3);
        set_u32(p, t as u32, 4); set_u32(p, f as u32, 5); set_u32(p, t1 as u32, 6); set_u32(p, f1 as u32, 7);
        p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(MTLSize { width: co, height: f1, depth: t1 }, MTLSize { width: co.min(64), height: 1, depth: 1 });
        let pso2 = self.pso(&format!("ln_relu_{co}"), &src, "ln_relu")?;
        p.enc.setComputePipelineState(&pso2);
        set_view(p, y, 0); set_view(p, norm_w, 1); set_f32(p, eps, 2);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(t1 * f1, 1), size(32, 1));
        Ok((t1, f1))
    }
    /// Chunked local attention with relative position bias (see `local_attn`); `e` = [win][nh][hd] fp32 relative key embeddings.
    #[allow(clippy::too_many_arguments)]
    pub fn local_attn(&mut self, p: &Pass, t: usize, nh: usize, hd: usize, win: usize, cap: f32, q: View, k: View, v: View, e: View, pds: View, invalid: View, ctx: View) -> Result<(), String> {
        let src = format!("#define ATTN\n#define NH {nh}\n#define HD {hd}\n#define WIN {win}\n{}", self.s.audio);
        let pso = self.pso(&format!("local_attn_{nh}_{hd}_{win}"), &src, "local_attn")?;
        p.enc.setComputePipelineState(&pso);
        let qscale = (hd as f32).powf(-0.5) / std::f32::consts::LN_2;
        let kscale = (1.0f32 + std::f32::consts::E).ln() / std::f32::consts::LN_2;
        set_view(p, q, 0); set_view(p, k, 1); set_view(p, v, 2); set_view(p, e, 3); set_view(p, pds, 4); set_view(p, ctx, 5); set_view(p, invalid, 6);
        set_f32(p, qscale, 7); set_f32(p, kscale, 8); set_f32(p, cap, 9);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(t, nh), size(32, 1));
        Ok(())
    }
    pub fn f32_copy(&mut self, p: &Pass, n: usize, x: View, y: View) -> Result<(), String> {
        let pso = self.pso("f32_copy", self.s.audio, "f32_copy")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, x, 0); set_view(p, y, 1); set_u32(p, n as u32, 2);
        p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(n, 1), size(256, 1));
        Ok(())
    }
    pub fn f32_to_bf16(&mut self, p: &Pass, n: usize, x: View, y: View) -> Result<(), String> {
        let pso = self.pso("f32_to_bf16", self.s.audio, "f32_to_bf16")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, x, 0); set_view(p, y, 1); set_u32(p, n as u32, 2);
        p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(n, 1), size(256, 1));
        Ok(())
    }
}
