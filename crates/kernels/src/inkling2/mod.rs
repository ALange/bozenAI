//! Inkling 2 Mini (`inkling2_loop`) kernel set. Self-contained: every `.metal` here belongs to this architecture only.
//!
//! The reference forward is `docs/inkling2.md`; the numeric oracle is MLX (mlx-vlm's `inkling2` model / oMLX's
//! `patches/inkling2`). Kernels that have no counterpart in the other architectures live in `msl/inkling.metal`; the
//! quantized affine matvec is this architecture's own copy of the parameterized `qmv` (8-bit g64 trunk weights).
use super::*;

/// One complete set of shader sources plus its pipeline namespace: `inkling2` (single-user) or `inkling2_b`
/// (`serve --concurrency`, own copies under `inkling2_batch/msl/`). Batch changes can never alter a single-user pipeline.
pub struct Srcs { pub ns: &'static str, main: &'static str, prefill: &'static str, qmv: &'static str }
pub static SINGLE: Srcs = Srcs { ns: "inkling2", main: include_str!("msl/inkling.metal"), prefill: include_str!("msl/prefill.metal"), qmv: include_str!("msl/qmv.metal") };
pub static BATCH: Srcs = Srcs { ns: "inkling2_b", main: include_str!("../inkling2_batch/msl/inkling.metal"),
    prefill: include_str!("../inkling2_batch/msl/prefill.metal"), qmv: include_str!("../inkling2_batch/msl/qmv.metal") };
/// Largest prefill chunk (rows) of the GEMM path.
pub const PREFILL_ROWS: usize = 2048;
/// Output row-pairs per expert threadgroup (the MoE is latency-bound at one).
const RT: usize = 4;

/// qmv launch geometry: `rt` output rows per threadgroup, `nsg` simdgroups splitting K.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QmvCfg { pub rt: usize, pub nsg: usize }

/// Same shape rule as the other architectures: long K on many rows splits K, short/narrow projections favour latency.
pub fn default_qmv_cfg(n: usize, k: usize) -> QmvCfg {
    // one simdgroup per output row: measured best for the 8-bit trunk at 1..16 rows (more threadgroups in flight)
    let (mut rt, mut nsg) = if n < 512 { (2, 8) } else { (1, 1) };
    if n >= 512 {   // dev sweep: INK_QMV_RT / INK_QMV_NSG
        if let Some(v) = std::env::var("INK_QMV_RT").ok().and_then(|v| v.parse().ok()) { rt = v; }
        if let Some(v) = std::env::var("INK_QMV_NSG").ok().and_then(|v| v.parse().ok()) { nsg = v; }
    }
    let cap = (k / 512).max(1);
    while nsg > cap { nsg /= 2; }
    QmvCfg { rt, nsg }
}

/// Which native float format a routed-expert projection uses.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ExpertFmt { NvFp4, MxFp8 }

impl ExpertFmt {
    pub fn bits(self) -> u32 { match self { ExpertFmt::NvFp4 => 4, ExpertFmt::MxFp8 => 8 } }
    pub fn group(self) -> u32 { match self { ExpertFmt::NvFp4 => 16, ExpertFmt::MxFp8 => 32 } }
    fn mode(self) -> u32 { match self { ExpertFmt::NvFp4 => 0, ExpertFmt::MxFp8 => 1 } }
}

/// v2 expert kernels (simdgroup per row); BOZEN_INK_MOE_V1=1 restores the first version.
fn moe_v2() -> bool { static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *V.get_or_init(|| std::env::var("BOZEN_INK_MOE_V1").is_err()) }
fn moe_v3() -> bool { static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *V.get_or_init(|| std::env::var("BOZEN_INK_MOE_V2").is_err()) }
/// rows per simdgroup of the v4 expert kernels: flattened 16-byte words a multiple of 32 (env INK_SGR4_ACT / _DOWN override)
fn sgr4(mode: u32, down: bool) -> usize {
    let key = if down { "INK_SGR4_DOWN" } else { "INK_SGR4_ACT" };
    if let Some(v) = std::env::var(key).ok().and_then(|v| v.parse().ok()) { return v; }
    match (mode, down) { (0, false) => 2, (0, true) => 8, (_, false) => 1, (_, true) => 4 }
}
fn moe_sgr() -> usize { static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new(); *V.get_or_init(|| std::env::var("INK_SGR").ok().and_then(|v| v.parse().ok()).unwrap_or(2)) }

/// Dev cost probe: BOZEN_INK_DUP=<launcher>[,..] dispatches that kernel twice (the delta is its cost).
fn dup(name: &str) -> bool { static S: std::sync::OnceLock<String> = std::sync::OnceLock::new(); S.get_or_init(|| std::env::var("BOZEN_INK_DUP").unwrap_or_default()).split(',').any(|x| x == name) }

pub struct Kernels {
    pub dev: Device,
    pub srcs: &'static Srcs,
    cache: HashMap<String, Pipeline>,
    /// loop-controller partials [36][128] f32 and router scores [512] f32 (allocated on first use)
    lc_part: Option<Buffer>,
    /// next attn_dec2_g call uses the shared-key v3 kernel (set by the caller for long contexts)
    pub attn_v3: bool,
    /// KV row index mask of the next kv_prep / kv_post / attention calls: u32::MAX = linear cache; 2^k - 1 = a ring of
    /// 2^k rows (sliding-window visits of the `--concurrency` set; the single-user shaders ignore it)
    pub kmask: u32,
    /// rows up to which the multi-row DECODE variants of the router / loop controller run (above: the prefill-chunk
    /// variants): MAX_ROWS for the single-user set, 64 for the batch set (verify rows of all sequences)
    pub dec_rows: usize,
    /// prefill: normalized rows widened to f32 for the router ([rows][H])
    pf_xf: Option<Buffer>,
    /// prefill loop-controller partials / hidden ([rows][48][65], [rows][64] f32)
    pf_loop: Option<(Buffer, Buffer)>,
    /// prefill MoE scratch: plan (cnt, off, list) + gathered rows / gate-up / act (allocated on first use)
    pf_moe: Option<(Buffer, Buffer, Buffer, Buffer, Buffer, Buffer)>,
    /// router scores + (bias, wts) for the next `moe_act` with the router top-k fused (set by `router_fused`)
    fused_route: Option<(Buffer, (Buffer, usize), (Buffer, usize), usize, f32)>,
    /// rotating slot of `lc_part` (up to 4 controller calls share a concurrent level)
    lc_next: usize,
    rt_sc: Option<Buffer>,
    /// expert-ordered MoE plan: counts [E], offsets [E], pair list [MAX_ROWS * topk]
    moe_plan: Option<(Buffer, Buffer, Buffer)>,
}

/// Inkling 2 Mini geometry, for the launchers' defaults.
pub const H: usize = 2304;
/// Rows of the multi-row forward (verify blocks and prefill chunks).
pub const MAX_ROWS: usize = 16;
pub const VOCAB: usize = 201024;
pub const UNPADDED_VOCAB: usize = 200058;
pub const KV_HEADS: usize = 8;
pub const HEADS: usize = 24;
pub const HEAD_DIM: usize = 128;
pub const MOE_EXPERTS: usize = 128;
pub const MOE_TOPK: usize = 8;
pub const MOE_INTER: usize = 1152;
pub const LOGIT_SOFTCAP: f32 = 30.0;
pub const RMS_EPS: f32 = 1e-6;

impl Kernels {
    pub fn new(dev: Device) -> Self { Self::with_srcs(dev, &SINGLE) }
    /// The `--concurrency` kernel set.
    pub fn new_batch(dev: Device) -> Self { Self::with_srcs(dev, &BATCH) }
    pub fn with_srcs(dev: Device, srcs: &'static Srcs) -> Self { Self { dev, srcs, cache: HashMap::new(), lc_part: None, attn_v3: false, kmask: u32::MAX, dec_rows: if srcs.ns == BATCH.ns { 64 } else { MAX_ROWS }, pf_xf: None, pf_loop: None, pf_moe: None, fused_route: None, lc_next: 0, rt_sc: None, moe_plan: None } }

    /// Look the pipeline up before building its source: the templated kernels format the whole `.metal` file, and
    /// doing that on every dispatch cost more than the kernels themselves.
    fn pso(&mut self, key: &str, src: impl FnOnce() -> String, func: &str) -> Result<Pipeline, String> {
        let k = format!("{}/{key}", self.srcs.ns);
        if let Some(p) = self.cache.get(&k) { return Ok(p.clone()); }
        pipeline(&self.dev, &mut self.cache, k, &src(), func)
    }

    pub fn begin(&self) -> Result<Pass, String> { super::begin(&self.dev) }

    /// y[m,n] = x[m,:] . dequant(W[n,:]), MLX affine layout with bf16 scales and biases (the 8-bit g64 trunk).
    pub fn qmv(&mut self, p: &Pass, cfg: QmvCfg, wt: &QWeight, m: usize, x: View, y: View) -> Result<(), String> {
        let (_src, _psrc, _qsrc) = (self.srcs.main, self.srcs.prefill, self.srcs.qmv);
        let (bits, gs, n, k) = (wt.bits, wt.group_size, wt.n, wt.k);
        assert!(bits == 4 || bits == 6 || bits == 8, "bits {bits}");
        assert!(k % 16 == 0 && k % gs as usize == 0);
        if m > 8 {
            // multi-row forward: balanced chunks of <= 8 rows, each a multi-row matvec (weights read once per chunk)
            let nc = m.div_ceil(8); let (base, extra) = (m / nc, m % nc);
            let mut r0 = 0;
            for c in 0..nc {
                let rows = base + (c < extra) as usize;
                self.qmv(p, cfg, wt, rows, View { buf: x.buf, offset: x.offset + r0 * k * 2 }, View { buf: y.buf, offset: y.offset + r0 * n * 2 })?;
                r0 += rows;
            }
            return Ok(());
        }
        let mt = if m >= 2 && m <= 8 { m } else { 1 };
        // aligned 8-bit codes (weights copied at load) and aligned activation rows: vector loads
        let a16 = (bits == 8 && wt.w.offset % 16 == 0 && x.offset % 8 == 0 && k % 16 == 0 && std::env::var("BOZEN_INK_QMV_NOVEC").is_err()) as u32;
        let pso = self.pso(&format!("qmv_{}_{}_{}_{}_{}_{a16}", bits, gs, cfg.rt, cfg.nsg, mt), || format!("#define BITS {bits}\n#define GS {gs}\n#define RT {}\n#define NSG {}\n#define MT {mt}\n#define ALIGN16 {a16}\n{}", cfg.rt, cfg.nsg, _qsrc), if mt > 1 { "qmv_mt" } else { "qmv" })?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, x, 0); set_wview(p, wt, 1); set_view(p, wt.scales, 2); set_view(p, wt.biases, 3); set_view(p, y, 4);
        set_u32(p, n as u32, 5); set_u32(p, k as u32, 6); set_u32(p, (wt.w.offset as u32 & 3) * 8, 7);
        let rows_y = if mt > 1 { 1 } else { m };
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(n.div_ceil(cfg.rt), rows_y), size(cfg.nsg * 32, 1));
        if dup("qmv") { p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(n.div_ceil(cfg.rt), rows_y), size(cfg.nsg * 32, 1)); }
        Ok(())
    }

    /// L2 clip of `rows` x `d` rows; `scale` is the per-head factor for q / r (None for k).
    /// `rows` groups of `d` values; with a scale, group g uses scale row `g % 24` ([24][d] per-head scales).
    pub fn l2_clip(&mut self, p: &Pass, x: View, scale: Option<View>, y: View, d: usize, rows: usize, thr: f32) -> Result<(), String> {
        self.l2_clip_h(p, x, scale, y, d, rows, thr, HEADS)
    }
    #[allow(clippy::too_many_arguments)]
    pub fn l2_clip_h(&mut self, p: &Pass, x: View, scale: Option<View>, y: View, d: usize, rows: usize, thr: f32, sheads: usize) -> Result<(), String> {
        let (_src, _psrc, _qsrc) = (self.srcs.main, self.srcs.prefill, self.srcs.qmv);
        let pso = self.pso(&format!("l2_clip_{}", scale.is_some() as u32), || format!("#define HAS_SCALE {}\n{}", scale.is_some() as u32, _src), "l2_clip")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, x, 0); set_view(p, scale.unwrap_or(x), 1); set_view(p, y, 2);
        set_u32(p, d as u32, 3); set_f32(p, thr, 4); set_u32(p, sheads.max(1) as u32, 5);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(rows, 1), size(1024, 1));
        if dup("l2_clip") { p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(rows, 1), size(1024, 1)); }
        Ok(())
    }

    /// Value norm without gamma: y = bf16(x * rsqrt(mean(x^2) + eps)).
    pub fn rms_ng(&mut self, p: &Pass, x: View, y: View, d: usize, rows: usize, eps: f32) -> Result<(), String> {
        let (_src, _psrc, _qsrc) = (self.srcs.main, self.srcs.prefill, self.srcs.qmv);
        let pso = self.pso("rms_ng", || _src.to_string(), "rms_ng")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, x, 0); set_view(p, y, 1); set_u32(p, d as u32, 2); set_f32(p, eps, 3);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(rows, 1), size(1024, 1));
        if dup("rms_ng") { p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(rows, 1), size(1024, 1)); }
        Ok(())
    }

    /// Static depthwise causal conv (kernel `k`) over `rows` time steps of `c` channels, plus its own input skip.
    /// `res` adds the layer residual unless it is `None` (block-boundary layers). Writes the next `k-1` state rows.
    pub fn sconv(&mut self, p: &Pass, x: View, state: View, w: View, res: Option<View>, y: View, nstate: View,
                 c: usize, rows: usize, div: f32) -> Result<(), String> {
        self.sconv_ss(p, x, state, w, res, y, nstate, c, rows, div, 0)
    }
    /// `sconv` with per-row state snapshots: the state after row r goes to `nstate` + r * `ss` floats (ss = 0: final only).
    #[allow(clippy::too_many_arguments)]
    pub fn sconv_ss(&mut self, p: &Pass, x: View, state: View, w: View, res: Option<View>, y: View, nstate: View,
                    c: usize, rows: usize, div: f32, ss: usize) -> Result<(), String> {
        self.sconv_x(p, x, state, w, res, y, nstate, c, rows, div, ss, None)
    }
    /// `sconv_ss` whose input is the MoE output combined on the fly: `x` = routed outputs [rows][topk][c],
    /// `comb` = (weights [rows][topk] f32, topk).
    #[allow(clippy::too_many_arguments)]
    pub fn sconv_x(&mut self, p: &Pass, x: View, state: View, w: View, res: Option<View>, y: View, nstate: View,
                   c: usize, rows: usize, div: f32, ss: usize, comb: Option<(View, usize)>) -> Result<(), String> {
        let (_src, _psrc, _qsrc) = (self.srcs.main, self.srcs.prefill, self.srcs.qmv);
        let k = 4usize;
        let cm = comb.is_some() as u32;
        let pso = self.pso(&format!("sconv_{}_{cm}", res.is_some() as u32), || format!("#define HAS_RES {}\n#define COMB {cm}\n{}", res.is_some() as u32, _src), "sconv")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, x, 0); set_view(p, state, 1); set_view(p, w, 2); set_view(p, res.unwrap_or(x), 3);
        set_view(p, y, 4); set_view(p, nstate, 5);
        set_u32(p, c as u32, 6); set_u32(p, rows as u32, 7); set_u32(p, k as u32, 8); set_f32(p, div, 9); set_u32(p, ss as u32, 10);
        set_view(p, comb.map_or(x, |c| c.0), 11); set_u32(p, comb.map_or(0, |c| c.1) as u32, 12);
        p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(c * rows, 1), size(256, 1));
        if dup("sconv") { p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(c * rows, 1), size(256, 1)); }
        Ok(())
    }

    /// Dynamic (input-dependent) conv of the global layers' K/V. `stat` is [k, c], `dyn` is [rows, heads*k].
    pub fn sconv_dyn(&mut self, p: &Pass, x: View, state: View, stat: View, dyn_w: View, y: View, nstate: View,
                     c: usize, rows: usize, heads: usize, div: f32) -> Result<(), String> {
        self.sconv_dyn_ss(p, x, state, stat, dyn_w, y, nstate, c, rows, heads, div, 0)
    }
    #[allow(clippy::too_many_arguments)]
    pub fn sconv_dyn_ss(&mut self, p: &Pass, x: View, state: View, stat: View, dyn_w: View, y: View, nstate: View,
                        c: usize, rows: usize, heads: usize, div: f32, ss: usize) -> Result<(), String> {
        let (_src, _psrc, _qsrc) = (self.srcs.main, self.srcs.prefill, self.srcs.qmv);
        let pso = self.pso("sconv_dyn", || _src.to_string(), "sconv_dyn")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, x, 0); set_view(p, state, 1); set_view(p, stat, 2); set_view(p, dyn_w, 3);
        set_view(p, y, 4); set_view(p, nstate, 5);
        set_u32(p, c as u32, 6); set_u32(p, rows as u32, 7); set_u32(p, 4, 8); set_u32(p, heads as u32, 9); set_f32(p, div, 10); set_u32(p, ss as u32, 11);
        p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(c * rows, 1), size(256, 1));
        if dup("sconv_dyn") { p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(c * rows, 1), size(256, 1)); }
        Ok(())
    }

    /// band[h,i,d] = sum_j r[i,h,j] * proj[j,d]  (the wide relative-distance table, recomputed per chunk)
    pub fn band_proj(&mut self, p: &Pass, r: View, proj: View, band: View, heads: usize, rows: usize, drel: usize, ext: usize) -> Result<(), String> {
        let (_src, _psrc, _qsrc) = (self.srcs.main, self.srcs.prefill, self.srcs.qmv);
        let pso = self.pso("band_proj", || _src.to_string(), "band_proj")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, r, 0); set_view(p, proj, 1); set_view(p, band, 2);
        set_u32(p, heads as u32, 3); set_u32(p, rows as u32, 4); set_u32(p, drel as u32, 5); set_u32(p, ext as u32, 6);
        p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(heads * rows * ext, 1), size(256, 1));
        if dup("band_proj") { p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(heads * rows * ext, 1), size(256, 1)); }
        Ok(())
    }

    /// Additive attention mask [heads, rows, keys+1] from the band table; the last column is the sink logit.
    #[allow(clippy::too_many_arguments)]
    pub fn band_mask(&mut self, p: &Pass, band: View, sink: View, mask: View, heads: usize, rows: usize, keys: usize,
                     ext: usize, qoff: i32, sliding: usize, tau: Option<(f32, f32)>) -> Result<(), String> {
        let (_src, _psrc, _qsrc) = (self.srcs.main, self.srcs.prefill, self.srcs.qmv);
        let pso = self.pso(&format!("band_mask_{}", tau.is_some() as u32), || format!("#define TAU {}\n{}", tau.is_some() as u32, _src), "band_mask")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, band, 0); set_view(p, sink, 1); set_view(p, mask, 2);
        set_u32(p, heads as u32, 3); set_u32(p, rows as u32, 4); set_u32(p, keys as u32, 5); set_u32(p, ext as u32, 6);
        set_u32(p, qoff as u32, 7); set_u32(p, sliding as u32, 8);
        let (alpha, floor) = tau.unwrap_or((0.0, 1.0));
        set_f32(p, alpha, 9); set_f32(p, floor, 10);
        p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(heads * rows * (keys + 1), 1), size(256, 1));
        if dup("band_mask") { p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(heads * rows * (keys + 1), 1), size(256, 1)); }
        Ok(())
    }

    /// GQA attention with an additive mask and a sink column. One simdgroup per (head, query row).
    #[allow(clippy::too_many_arguments)]
    pub fn attn(&mut self, p: &Pass, q: View, kc: View, vc: View, mask: View, out: View, rows: usize, keys: usize, scale: f32) -> Result<(), String> {
        let (_src, _psrc, _qsrc) = (self.srcs.main, self.srcs.prefill, self.srcs.qmv);
        let pso = self.pso("attn", || _src.to_string(), "attn")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, q, 0); set_view(p, kc, 1); set_view(p, vc, 2); set_view(p, mask, 3); set_view(p, out, 4);
        set_u32(p, HEADS as u32, 5); set_u32(p, KV_HEADS as u32, 6); set_u32(p, HEAD_DIM as u32, 7);
        set_u32(p, rows as u32, 8); set_u32(p, keys as u32, 9); set_f32(p, scale, 10);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(HEADS, rows), size(32, 1));
        if dup("attn") { p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(HEADS, rows), size(32, 1)); }
        Ok(())
    }

    /// Decode attention (one query row) with the band / window / tau / sink folded in: no mask tensor. `part` needs
    /// 24 * nsplit * 130 floats. Returns nothing; writes `out` [24 * 128].
    #[allow(clippy::too_many_arguments)]
    /// `t` query rows at positions keys0 - 1 + r (row r sees the keys up to itself); `alpha` = 0 on sliding layers,
    /// else the log-tau factor of q and the band is applied per row inside the kernel. band [24][t][EXT], sink [t][24].
    pub fn attn_dec2(&mut self, p: &Pass, q: View, kc: View, vc: View, band: View, sink: View, part: View, out: View,
                     keys0: usize, ext: usize, sliding: usize, alpha: f32, floor: f32, scale: f32, nsplit: usize, t: usize) -> Result<(), String> {
        self.attn_dec2_g(p, q, kc, vc, band, sink, part, out, keys0, ext, sliding, alpha, floor, scale, nsplit, t, None)
    }
    /// `attn_dec2` with the output gate (`out = attn * sigmoid(gate)`, gate [t][3072]) fused into the combine.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_dec2_g(&mut self, p: &Pass, q: View, kc: View, vc: View, band: View, sink: View, part: View, out: View,
                       keys0: usize, ext: usize, sliding: usize, alpha: f32, floor: f32, scale: f32, nsplit: usize, t: usize, gate: Option<View>) -> Result<(), String> {
        self.attn_dec2_part(p, q, kc, vc, band, part, keys0, ext, sliding, alpha, floor, scale, nsplit, t)?;
        p.barrier();
        if !(t <= MAX_ROWS && self.attn_v3) && dup("attn_dec2") { p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(HEADS, nsplit), size(256, 1)); }
        self.attn_dec2_comb(p, part, sink, out, nsplit, t, gate)?;
        if !(t <= MAX_ROWS && self.attn_v3) && dup("attn_dec2") { p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(HEADS, 1), size(32, 1)); }
        Ok(())
    }
    /// The split-key partials of `attn_dec2_g` (v3 kernel when `attn_v3` is set and t <= MAX_ROWS).
    pub fn attn_dec2_part(&mut self, p: &Pass, q: View, kc: View, vc: View, band: View, part: View,
                          keys0: usize, ext: usize, sliding: usize, alpha: f32, floor: f32, scale: f32, nsplit: usize, t: usize) -> Result<(), String> {
        let (_src, _psrc, _qsrc) = (self.srcs.main, self.srcs.prefill, self.srcs.qmv);
        if t <= MAX_ROWS && self.attn_v3 {
            // v3: one threadgroup per (kv head, split) serves all 3 query heads x t rows from the same key loads
            let pso = self.plain(if std::env::var("BOZEN_INK_ATTN_V4").is_ok() { "attn_dec4" } else { "attn_dec3" })?;
            p.enc.setComputePipelineState(&pso);
            set_view(p, q, 0); set_view(p, kc, 1); set_view(p, vc, 2); set_view(p, band, 3); set_view(p, part, 4);
            set_u32(p, keys0 as u32, 5); set_u32(p, ext as u32, 6); set_u32(p, sliding as u32, 7); set_f32(p, alpha, 8); set_f32(p, scale, 9);
            set_u32(p, nsplit as u32, 10); set_u32(p, t as u32, 11); set_f32(p, floor, 12); set_u32(p, self.kmask, 13);
            p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(KV_HEADS, nsplit), size(32 * t, 1));
            return Ok(());
        }
        let pso = self.pso("attn_dec2", || _src.to_string(), "attn_dec2")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, q, 0); set_view(p, kc, 1); set_view(p, vc, 2); set_view(p, band, 3); set_view(p, part, 4);
        set_u32(p, keys0 as u32, 5); set_u32(p, ext as u32, 6); set_u32(p, sliding as u32, 7); set_f32(p, alpha, 8); set_f32(p, scale, 9); set_u32(p, nsplit as u32, 10);
        set_u32(p, t as u32, 11); set_f32(p, floor, 12); set_u32(p, self.kmask, 13);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(MTLSize { width: HEADS, height: nsplit, depth: t }, size(256, 1));
        Ok(())
    }
    /// Combine of the `attn_dec2_part` partials with the sink logit (+ the output gate).
    pub fn attn_dec2_comb(&mut self, p: &Pass, part: View, sink: View, out: View, nsplit: usize, t: usize, gate: Option<View>) -> Result<(), String> {
        let _src = self.srcs.main;
        let pso = self.pso("attn_dec2_combine", || _src.to_string(), "attn_dec2_combine")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, gate.unwrap_or(sink), 4); set_u32(p, gate.is_some() as u32, 5);
        set_view(p, part, 0); set_view(p, sink, 1); set_view(p, out, 2); set_u32(p, nsplit as u32, 3);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(HEADS, t), size(32, 1));
        Ok(())
    }
    pub fn attn_res(&mut self, p: &Pass, blocks: &[View], partial: View, query: View, out: View, q: usize, eps: f32) -> Result<(), String> {
        self.attn_res_rows(p, blocks, partial, query, out, q, eps, 1)
    }
    /// `t` rows: states [t][H], out [q][t][H] (the message bank is the same mixer with q = 4).
    #[allow(clippy::too_many_arguments)]
    pub fn attn_res_rows(&mut self, p: &Pass, blocks: &[View], partial: View, query: View, out: View, q: usize, eps: f32, t: usize) -> Result<(), String> {
        let (_src, _psrc, _qsrc) = (self.srcs.main, self.srcs.prefill, self.srcs.qmv);
        if H == 2304 && std::env::var("BOZEN_INK_ATTNRES_V2").is_err() && std::env::var("BOZEN_INK_ATTNRES_V1").is_err() {
            let pso = self.plain("attn_res3")?;
            p.enc.setComputePipelineState(&pso);
            let n = blocks.len() + 1;
            assert!(n <= 5, "at most four blocks");
            for i in 0..4 { set_view(p, blocks.get(i).copied().unwrap_or(partial), i); }
            set_view(p, partial, 4); set_view(p, query, 5); set_view(p, out, 6);
            set_u32(p, n as u32, 7); set_u32(p, H as u32, 8); set_u32(p, q as u32, 9); set_f32(p, eps, 10); set_u32(p, t as u32, 11);
            p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(q, t), size(576, 1));
            return Ok(());
        }
        if t > 1 || std::env::var("BOZEN_INK_ATTNRES_V1").is_err() {
            let pso = self.pso("attn_res2", || _src.to_string(), "attn_res2")?;
            p.enc.setComputePipelineState(&pso);
            let n = blocks.len() + 1;
            assert!(n <= 5, "at most four blocks");
            for i in 0..4 { set_view(p, blocks.get(i).copied().unwrap_or(partial), i); }
            set_view(p, partial, 4); set_view(p, query, 5); set_view(p, out, 6);
            set_u32(p, n as u32, 7); set_u32(p, H as u32, 8); set_u32(p, q as u32, 9); set_f32(p, eps, 10); set_u32(p, t as u32, 11);
            p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(q, t), size(256, 1));
            return Ok(());
        }
        let v1 = std::env::var("BOZEN_INK_ATTNRES_V1").is_ok();
        let pso = if v1 { self.pso("attn_res", || _src.to_string(), "attn_res")? } else { self.pso("attn_res2", || _src.to_string(), "attn_res2")? };
        p.enc.setComputePipelineState(&pso);
        let n = blocks.len() + 1;
        assert!(n <= 5, "at most four blocks");
        for i in 0..4 { set_view(p, blocks.get(i).copied().unwrap_or(partial), i); }
        set_view(p, partial, 4); set_view(p, query, 5); set_view(p, out, 6);
        set_u32(p, n as u32, 7); set_u32(p, H as u32, 8); set_u32(p, q as u32, 9); set_f32(p, eps, 10);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(q, 1), size(if v1 { 1024 } else { 256 }, 1));
        if dup("attn_res") { p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(q, 1), size(if v1 { 1024 } else { 256 }, 1)); }
        Ok(())
    }

    /// sigmoid router: top-k experts (by score + bias, as the reference) and route weights (renormalized x route_scale).
    pub fn router(&mut self, p: &Pass, x: View, w: View, bias: View, inds: View, wts: View, experts: usize, topk: usize, route_scale: f32) -> Result<(), String> {
        self.router_rows(p, x, w, bias, inds, wts, experts, topk, route_scale, 1)
    }
    /// `t` rows: x [t][H], inds / wts [t][topk].
    #[allow(clippy::too_many_arguments)]
    /// MLP norm + router logits in one dispatch (h32 f32 rows -> normalized bf16 rows `xn` + scores); the top-k selection is
    /// deferred into the next `moe_act` (v4 kernels), which publishes `inds` / `wts`. Returns false when not applicable.
    #[allow(clippy::too_many_arguments)]
    pub fn router_fused(&mut self, p: &Pass, h: View, norm_w: View, xn: View, w: View, bias: View, inds: View, wts: View, experts: usize, route_scale: f32, t: usize,
                        w13: View) -> Result<bool, String> {
        let (_src, _psrc, _qsrc) = (self.srcs.main, self.srcs.prefill, self.srcs.qmv);
        // the consumer is moe_act's v4 path (aligned experts)
        let v4 = moe_v3() && w13.offset % 16 == 0 && std::env::var("BOZEN_INK_MOE_V3").is_err();
        if !v4 || H != 2304 || t > self.dec_rows || w.offset % 16 != 0 || experts > 256 || std::env::var("BOZEN_INK_ROUTE_V3").is_ok() { return Ok(false); }
        if self.rt_sc.is_none() { self.rt_sc = Some(self.dev.alloc(PREFILL_ROWS * 512 * 4)?); }
        let scb = self.rt_sc.clone().unwrap();
        let pso = self.plain("router_norm3")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, h, 0); set_view(p, w, 1); set_view(p, View::new(&scb), 2); set_u32(p, H as u32, 3); set_u32(p, experts as u32, 4); set_u32(p, t as u32, 5);
        set_view(p, norm_w, 6); set_view(p, xn, 7); set_f32(p, RMS_EPS, 8);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(experts, 1), size(256, 1));
        if std::env::var("BOZEN_INK_TOPK_IN_MOE").is_ok() {
            // top-k inside moe_act (saves a level at one row; slower with several rows: every simdgroup redoes it)
            self.fused_route = Some((scb, (bias.buf.clone(), bias.offset), (wts.buf.clone(), wts.offset), experts, route_scale));
            return Ok(true);
        }
        p.barrier();
        let pso = self.pso("router_topk2", || _src.to_string(), "router_topk2")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, View::new(&scb), 0); set_view(p, bias, 1); set_view(p, inds, 2); set_view(p, wts, 3);
        set_u32(p, experts as u32, 4); set_u32(p, MOE_TOPK as u32, 5); set_f32(p, route_scale, 6);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(t, 1), size(32, 1));
        Ok(true)
    }
    pub fn router_rows(&mut self, p: &Pass, x: View, w: View, bias: View, inds: View, wts: View, experts: usize, topk: usize, route_scale: f32, t: usize) -> Result<(), String> {
        let (_src, _psrc, _qsrc) = (self.srcs.main, self.srcs.prefill, self.srcs.qmv);
        if t > 1 || std::env::var("BOZEN_INK_ROUTER_V1").is_err() {
            if self.rt_sc.is_none() { self.rt_sc = Some(self.dev.alloc(PREFILL_ROWS * 512 * 4)?); }
            let scb = self.rt_sc.clone().unwrap();
            if t > self.dec_rows && experts == 128 && std::env::var("BOZEN_INK_ROUTER_SIMT").is_err() {
                // prefill chunk: f32 simdgroup matrices over the widened normalized rows
                if self.pf_xf.is_none() { self.pf_xf = Some(self.dev.alloc(PREFILL_ROWS * H * 4)?); }
                let xf = self.pf_xf.clone().unwrap();
                let pso = self.plain("widen_f32")?;
                p.enc.setComputePipelineState(&pso);
                set_view(p, x, 0); set_view(p, View::new(&xf), 1); set_u32(p, (t * H) as u32, 2);
                p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(t * H / 4, 1), size(256, 1));
                p.barrier();
                let pso = self.plain("router_mma")?;
                p.enc.setComputePipelineState(&pso);
                set_view(p, View::new(&xf), 0); set_view(p, w, 1); set_view(p, View::new(&scb), 2); set_u32(p, H as u32, 3); set_u32(p, t as u32, 4);
                p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(t.div_ceil(32), 4), size(128, 1));
            } else if H == 2304 && t <= MAX_ROWS && w.offset % 16 == 0 && std::env::var("BOZEN_INK_ROUTER_V2").is_err() {
                let pso = self.plain("router_logits3")?;
                p.enc.setComputePipelineState(&pso);
                set_view(p, x, 0); set_view(p, w, 1); set_view(p, View::new(&scb), 2); set_u32(p, H as u32, 3); set_u32(p, experts as u32, 4); set_u32(p, t as u32, 5);
                p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(experts, 1), size(256, 1));
            } else {
            let pso = self.pso("router_logits", || _src.to_string(), "router_logits")?;
            p.enc.setComputePipelineState(&pso);
            set_view(p, x, 0); set_view(p, w, 1); set_view(p, View::new(&scb), 2); set_u32(p, H as u32, 3); set_u32(p, experts as u32, 4);
            p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(experts.div_ceil(4), t), size(128, 1));
            }
            p.barrier();
            let pso = self.pso("router_topk2", || _src.to_string(), "router_topk2")?;
            p.enc.setComputePipelineState(&pso);
            set_view(p, View::new(&scb), 0); set_view(p, bias, 1); set_view(p, inds, 2); set_view(p, wts, 3);
            set_u32(p, experts as u32, 4); set_u32(p, topk as u32, 5); set_f32(p, route_scale, 6);
            p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(t, 1), size(32, 1));
            return Ok(());
        }
        let pso = self.pso(&format!("router_{experts}_{topk}"), || _src.to_string(), "router")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, x, 0); set_view(p, w, 1); set_view(p, bias, 2); set_view(p, inds, 3); set_view(p, wts, 4);
        set_u32(p, H as u32, 5); set_u32(p, experts as u32, 6); set_u32(p, topk as u32, 7); set_f32(p, route_scale, 8);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(1, 1), size(1024, 1));
        if dup("router") { p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(1, 1), size(1024, 1)); }
        Ok(())
    }

    /// Routed experts, gate+up+softcapped SwiGLU: `act[pair, i]` for interleaved w13 rows (2i = gate, 2i+1 = up).
    #[allow(clippy::too_many_arguments)]
    pub fn moe_act(&mut self, p: &Pass, fmt: ExpertFmt, x: View, w: View, scales: View, gscale: Option<View>, inds: View, act: View,
                   inter: usize, k: usize, pairs: usize, topk: usize, gate_cap: f32, up_cap: f32) -> Result<(), String> {
        let (_src, _psrc, _qsrc) = (self.srcs.main, self.srcs.prefill, self.srcs.qmv);
        let (mode, bits, gs) = (fmt.mode(), fmt.bits(), fmt.group());
        if moe_v3() && w.offset % 16 == 0 && k % 32 == 0 && std::env::var("BOZEN_INK_MOE_V3").is_err() {
            let sgr = sgr4(mode, false);
            let pso = self.pso(&format!("moe_act4_{mode}_{sgr}"), || format!("#define MODE {mode}\n#define BITS {bits}\n#define GS {gs}\n#define RT {RT}\n#define SGR {sgr}\n{_src}"), "moe_act4")?;
            p.enc.setComputePipelineState(&pso);
            set_view(p, x, 0); set_view(p, w, 1); set_view(p, scales, 2); set_view(p, gscale.unwrap_or(scales), 3);
            set_view(p, inds, 4); set_view(p, act, 5);
            set_u32(p, inter as u32, 6); set_u32(p, k as u32, 7); set_u32(p, topk as u32, 8);
            set_f32(p, gate_cap, 9); set_f32(p, up_cap, 10);
            let fr = self.fused_route.take();
            match fr {
                Some((ref sc_, ref bias, ref wts, e, rs)) => {
                    set_view(p, View { buf: sc_, offset: 0 }, 11); set_view(p, View { buf: &bias.0, offset: bias.1 }, 12);
                    set_view(p, View { buf: &wts.0, offset: wts.1 }, 13); set_u32(p, 1, 14); set_u32(p, e as u32, 15); set_f32(p, rs, 16);
                }
                None => { set_view(p, x, 11); set_view(p, x, 12); set_view(p, x, 13); set_u32(p, 0, 14); set_u32(p, 0, 15); set_f32(p, 0.0, 16); }
            }
            p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(inter.div_ceil(4 * sgr), pairs), size(128, 1));
            if dup("moe_act") { p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(inter.div_ceil(4 * sgr), pairs), size(128, 1)); }
            return Ok(());
        }
        if moe_v3() {
            let sgr = moe_sgr();
            let pso = self.pso(&format!("moe_act3_{mode}_{sgr}"), || format!("#define MODE {mode}\n#define BITS {bits}\n#define GS {gs}\n#define RT {RT}\n#define SGR {sgr}\n{_src}"), "moe_act3")?;
            p.enc.setComputePipelineState(&pso);
            let wa = View { buf: w.buf, offset: w.offset & !3 };
            set_view(p, x, 0); set_view(p, wa, 1); set_view(p, scales, 2); set_view(p, gscale.unwrap_or(scales), 3);
            set_view(p, inds, 4); set_view(p, act, 5);
            set_u32(p, inter as u32, 6); set_u32(p, k as u32, 7); set_u32(p, topk as u32, 8);
            set_f32(p, gate_cap, 9); set_f32(p, up_cap, 10); set_u32(p, (w.offset as u32 & 3) * 8, 11);
            p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(inter.div_ceil(4 * sgr), pairs), size(128, 1));
            if dup("moe_act") { p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(inter.div_ceil(4 * sgr), pairs), size(128, 1)); }
            return Ok(());
        }
        if moe_v2() {
            let sgr = moe_sgr();
            let pso = self.pso(&format!("moe_act2_{mode}_{sgr}"), || format!("#define MODE {mode}\n#define BITS {bits}\n#define GS {gs}\n#define RT {RT}\n#define SGR {sgr}\n{_src}"), "moe_act2")?;
            p.enc.setComputePipelineState(&pso);
            set_view(p, x, 0); set_view(p, w, 1); set_view(p, scales, 2); set_view(p, gscale.unwrap_or(scales), 3);
            set_view(p, inds, 4); set_view(p, act, 5);
            set_u32(p, inter as u32, 6); set_u32(p, k as u32, 7); set_u32(p, topk as u32, 8);
            set_f32(p, gate_cap, 9); set_f32(p, up_cap, 10);
            p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(inter.div_ceil(4 * sgr), pairs), size(128, 1));
            if dup("moe_act") { p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(inter.div_ceil(4 * sgr), pairs), size(128, 1)); }
            return Ok(());
        }
        let pso = self.pso(&format!("moe_act_{mode}"), || format!("#define MODE {}\n#define BITS {}\n#define GS {}\n#define RT {}\n{}", mode, bits, gs, RT, _src), "moe_act")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, x, 0); set_view(p, w, 1); set_view(p, scales, 2); set_view(p, gscale.unwrap_or(scales), 3);
        set_view(p, inds, 4); set_view(p, act, 5);
        set_u32(p, inter as u32, 6); set_u32(p, k as u32, 7); set_u32(p, topk as u32, 8);
        set_f32(p, gate_cap, 9); set_f32(p, up_cap, 10);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(inter.div_ceil(RT), pairs), size(128, 1));
        if dup("moe_act") { p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(inter.div_ceil(RT), pairs), size(128, 1)); }
        Ok(())
    }

    /// Routed experts, down projection: `y[pair, n] = w2[expert] . act[pair]`.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_down(&mut self, p: &Pass, fmt: ExpertFmt, act: View, w: View, scales: View, gscale: Option<View>, inds: View, y: View,
                    n: usize, k: usize, pairs: usize, topk: usize) -> Result<(), String> {
        let (_src, _psrc, _qsrc) = (self.srcs.main, self.srcs.prefill, self.srcs.qmv);
        let (mode, bits, gs) = (fmt.mode(), fmt.bits(), fmt.group());
        if moe_v3() && w.offset % 16 == 0 && k % 32 == 0 && std::env::var("BOZEN_INK_MOE_V3").is_err() {
            let sgr = sgr4(mode, true);
            let pso = self.pso(&format!("moe_down4_{mode}_{sgr}"), || format!("#define MODE {mode}\n#define BITS {bits}\n#define GS {gs}\n#define RT {RT}\n#define SGR {sgr}\n{_src}"), "moe_down4")?;
            p.enc.setComputePipelineState(&pso);
            set_view(p, act, 0); set_view(p, w, 1); set_view(p, scales, 2); set_view(p, gscale.unwrap_or(scales), 3);
            set_view(p, inds, 4); set_view(p, y, 5);
            set_u32(p, n as u32, 6); set_u32(p, k as u32, 7); set_u32(p, topk as u32, 8);
            p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(n.div_ceil(4 * sgr), pairs), size(128, 1));
            if dup("moe_down") { p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(n.div_ceil(4 * sgr), pairs), size(128, 1)); }
            return Ok(());
        }
        if moe_v3() {
            let sgr = moe_sgr();
            let pso = self.pso(&format!("moe_down3_{mode}_{sgr}"), || format!("#define MODE {mode}\n#define BITS {bits}\n#define GS {gs}\n#define RT {RT}\n#define SGR {sgr}\n{_src}"), "moe_down3")?;
            p.enc.setComputePipelineState(&pso);
            let wa = View { buf: w.buf, offset: w.offset & !3 };
            set_view(p, act, 0); set_view(p, wa, 1); set_view(p, scales, 2); set_view(p, gscale.unwrap_or(scales), 3);
            set_view(p, inds, 4); set_view(p, y, 5);
            set_u32(p, n as u32, 6); set_u32(p, k as u32, 7); set_u32(p, topk as u32, 8); set_u32(p, (w.offset as u32 & 3) * 8, 9);
            p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(n.div_ceil(4 * sgr), pairs), size(128, 1));
            if dup("moe_down") { p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(n.div_ceil(4 * sgr), pairs), size(128, 1)); }
            return Ok(());
        }
        if moe_v2() {
            let sgr = moe_sgr();
            let pso = self.pso(&format!("moe_down2_{mode}_{sgr}"), || format!("#define MODE {mode}\n#define BITS {bits}\n#define GS {gs}\n#define RT {RT}\n#define SGR {sgr}\n{_src}"), "moe_down2")?;
            p.enc.setComputePipelineState(&pso);
            set_view(p, act, 0); set_view(p, w, 1); set_view(p, scales, 2); set_view(p, gscale.unwrap_or(scales), 3);
            set_view(p, inds, 4); set_view(p, y, 5);
            set_u32(p, n as u32, 6); set_u32(p, k as u32, 7); set_u32(p, topk as u32, 8);
            p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(n.div_ceil(4 * sgr), pairs), size(128, 1));
            if dup("moe_down") { p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(n.div_ceil(4 * sgr), pairs), size(128, 1)); }
            return Ok(());
        }
        let pso = self.pso(&format!("moe_down_{mode}"), || format!("#define MODE {}\n#define BITS {}\n#define GS {}\n#define RT {}\n{}", mode, bits, gs, RT, _src), "moe_down")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, act, 0); set_view(p, w, 1); set_view(p, scales, 2); set_view(p, gscale.unwrap_or(scales), 3);
        set_view(p, inds, 4); set_view(p, y, 5);
        set_u32(p, n as u32, 6); set_u32(p, k as u32, 7); set_u32(p, topk as u32, 8);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(n.div_ceil(RT), pairs), size(128, 1));
        if dup("moe_down") { p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(n.div_ceil(RT), pairs), size(128, 1)); }
        Ok(())
    }

    /// Multi-row routed experts, expert-ordered: each expert's weights are decoded once for all the rows routed to it
    /// (`pairs` = rows x topk <= MAX_ROWS x topk). act / y as in moe_act / moe_down.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_rows(&mut self, p: &Pass, fmt: ExpertFmt, x: View, w13: View, s13: View, g13: Option<View>, w2: View, s2: View, g2: Option<View>,
                    inds: View, act: View, y: View, inter: usize, pairs: usize, topk: usize, experts: usize, gate_cap: f32, up_cap: f32) -> Result<(), String> {
        let (_src, _psrc, _qsrc) = (self.srcs.main, self.srcs.prefill, self.srcs.qmv);
        assert!(pairs <= MAX_ROWS * topk && experts <= 512);
        if self.moe_plan.is_none() { self.moe_plan = Some((self.dev.alloc(512 * 4)?, self.dev.alloc(512 * 4)?, self.dev.alloc(MAX_ROWS * 64 * 4)?)); }
        let (cnt, off, list) = self.moe_plan.clone().unwrap();
        let (mode, bits, gs) = (fmt.mode(), fmt.bits(), fmt.group());
        let pso = self.pso("moe_plan", || _src.to_string(), "moe_plan")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, inds, 0); set_view(p, View::new(&cnt), 1); set_view(p, View::new(&off), 2); set_view(p, View::new(&list), 3);
        set_u32(p, pairs as u32, 4); set_u32(p, experts as u32, 5);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(1, 1), size(experts.next_power_of_two().max(32), 1));
        p.barrier();
        let defs = format!("#define MODE {mode}\n#define BITS {bits}\n#define GS {gs}\n#define RT {RT}\n#define SGR 1\n#define MAXP {MAX_ROWS}\n");
        let pso = self.pso(&format!("moe_act_e_{mode}"), || format!("{defs}{_src}"), "moe_act_e")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, x, 0); set_view(p, w13, 1); set_view(p, s13, 2); set_view(p, g13.unwrap_or(s13), 3);
        set_view(p, View::new(&cnt), 4); set_view(p, View::new(&off), 5); set_view(p, View::new(&list), 6); set_view(p, act, 7);
        set_u32(p, inter as u32, 8); set_u32(p, H as u32, 9); set_u32(p, topk as u32, 10); set_f32(p, gate_cap, 11); set_f32(p, up_cap, 12);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(inter.div_ceil(4), experts), size(128, 1));
        if dup("moe_rows") { p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(inter.div_ceil(4), experts), size(128, 1)); }
        p.barrier();
        let pso = self.pso(&format!("moe_down_e_{mode}"), || format!("{defs}{_src}"), "moe_down_e")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, act, 0); set_view(p, w2, 1); set_view(p, s2, 2); set_view(p, g2.unwrap_or(s2), 3);
        set_view(p, View::new(&cnt), 4); set_view(p, View::new(&off), 5); set_view(p, View::new(&list), 6); set_view(p, y, 7);
        set_u32(p, H as u32, 8); set_u32(p, inter as u32, 9);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(H.div_ceil(4), experts), size(128, 1));
        if dup("moe_rows") { p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(H.div_ceil(4), experts), size(128, 1)); }
        Ok(())
    }

    /// out[token, i] = sum_r wts[token, r] * y[token*topk+r, i]
    pub fn moe_combine(&mut self, p: &Pass, y: View, wts: View, out: View, tokens: usize, topk: usize) -> Result<(), String> {
        let (_src, _psrc, _qsrc) = (self.srcs.main, self.srcs.prefill, self.srcs.qmv);
        let pso = self.pso("moe_combine", || _src.to_string(), "moe_combine")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, y, 0); set_view(p, wts, 1); set_view(p, out, 2);
        set_u32(p, topk as u32, 3); set_u32(p, H as u32, 4);
        p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(tokens * H, 1), size(256, 1));
        if dup("moe_combine") { p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(tokens * H, 1), size(256, 1)); }
        Ok(())
    }

    /// Loop message bank: `msgs[q] = softmax_n(query[q].rms_norm(states)[n] * H^-0.5) @ rms_norm(states)[n]`.
    pub fn msg_bank(&mut self, p: &Pass, blocks: &[View], partial: View, query: View, msgs: View, q: usize, eps: f32) -> Result<(), String> {
        let (_src, _psrc, _qsrc) = (self.srcs.main, self.srcs.prefill, self.srcs.qmv);
        if std::env::var("BOZEN_INK_ATTNRES_V1").is_err() { return self.attn_res_rows(p, blocks, partial, query, msgs, q, eps, 1); }
        let pso = self.pso("msg_bank", || _src.to_string(), "msg_bank")?;
        p.enc.setComputePipelineState(&pso);
        let n = blocks.len() + 1;
        for i in 0..4 { set_view(p, blocks.get(i).copied().unwrap_or(partial), i); }
        set_view(p, partial, 4); set_view(p, query, 5); set_view(p, msgs, 6);
        set_u32(p, n as u32, 7); set_u32(p, H as u32, 8); set_u32(p, q as u32, 9); set_f32(p, eps, 10);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(1, 1), size(1024, 1));
        if dup("msg_bank") { p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(1, 1), size(1024, 1)); }
        Ok(())
    }

    /// Loop message controller: `out = (1 - tanh(forget)) * x + tanh(gain) * msg`.
    /// `down` is [2, H, rank], `gain_forget` is [rank, 2H] (`[gain^T | forget^T]`).
    pub fn loop_ctl(&mut self, p: &Pass, x: View, msg: View, down: View, gain_forget: View, out: View, rank: usize) -> Result<(), String> {
        self.loop_ctl_rows(p, x, msg, down, gain_forget, out, rank, 1)
    }
    /// `t` rows: x / msg / out [t][H] f32.
    #[allow(clippy::too_many_arguments)]
    pub fn loop_ctl_rows(&mut self, p: &Pass, x: View, msg: View, down: View, gain_forget: View, out: View, rank: usize, t: usize) -> Result<(), String> {
        let (_src, _psrc, _qsrc) = (self.srcs.main, self.srcs.prefill, self.srcs.qmv);
        if rank == 64 && t > self.dec_rows && H % 32 == 0 && std::env::var("BOZEN_INK_LOOP_V2").is_err() && std::env::var("BOZEN_INK_LOOP_SIMT").is_err() {
            // prefill chunk: f32 simdgroup-matrix products (32 rows per threadgroup)
            if self.pf_loop.is_none() { self.pf_loop = Some((self.dev.alloc(PREFILL_ROWS * 48 * 65 * 4)?, self.dev.alloc(PREFILL_ROWS * 64 * 4)?)); }
            let (_, hid) = self.pf_loop.clone().unwrap();
            let pso = self.plain("loop_mma_hid")?;
            p.enc.setComputePipelineState(&pso);
            set_view(p, x, 0); set_view(p, msg, 1); set_view(p, down, 2); set_view(p, View::new(&hid), 3); set_u32(p, H as u32, 4); set_u32(p, t as u32, 5); set_f32(p, RMS_EPS, 6);
            p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(t.div_ceil(32), 1), size(128, 1));
            p.barrier();
            let pso = self.plain("loop_mma_out")?;
            p.enc.setComputePipelineState(&pso);
            set_view(p, x, 0); set_view(p, msg, 1); set_view(p, gain_forget, 2); set_view(p, View::new(&hid), 3); set_view(p, out, 4);
            set_u32(p, H as u32, 5); set_u32(p, t as u32, 6);
            p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(H / 32, t.div_ceil(32)), size(128, 1));
            return Ok(());
        }
        if rank == 64 && t > self.dec_rows && std::env::var("BOZEN_INK_LOOP_V2").is_err() {
            // prefill chunk: weights held in registers over 16 rows, per-row partial reduction once
            if self.pf_loop.is_none() { self.pf_loop = Some((self.dev.alloc(PREFILL_ROWS * 48 * 65 * 4)?, self.dev.alloc(PREFILL_ROWS * 64 * 4)?)); }
            let (part, hid) = self.pf_loop.clone().unwrap();
            let pso = self.plain("loop_hid4")?;
            p.enc.setComputePipelineState(&pso);
            set_view(p, x, 0); set_view(p, msg, 1); set_view(p, down, 2); set_view(p, View::new(&part), 3); set_u32(p, H as u32, 4); set_u32(p, t as u32, 5);
            p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(48, t.div_ceil(16)), size(256, 1));
            p.barrier();
            let pso = self.plain("loop_red")?;
            p.enc.setComputePipelineState(&pso);
            set_view(p, View::new(&part), 0); set_view(p, View::new(&hid), 1); set_u32(p, H as u32, 2); set_f32(p, RMS_EPS, 3);
            p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(t, 1), size(64, 1));
            p.barrier();
            let pso = self.plain("loop_out4")?;
            p.enc.setComputePipelineState(&pso);
            set_view(p, x, 0); set_view(p, msg, 1); set_view(p, gain_forget, 2); set_view(p, View::new(&hid), 3); set_view(p, out, 4);
            set_u32(p, H as u32, 5); set_u32(p, t as u32, 6);
            p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(H.div_ceil(32), t.div_ceil(16)), size(256, 1));
            return Ok(());
        }
        if rank == 64 && (2 * H) % 48 == 0 && H % 24 == 0 && std::env::var("BOZEN_INK_LOOP_V2").is_err() {
            // v3: 48 dot groups (raw dots + sums of squares), then 72 output groups with the RMS factors applied there
            if self.lc_part.is_none() { self.lc_part = Some(self.dev.alloc(4 * PREFILL_ROWS * 36 * 128 * 4)?); }
            let part = self.lc_part.clone().unwrap();
            let slot = self.lc_next; self.lc_next = (self.lc_next + 1) % 4;
            let pv = View { buf: &part, offset: slot * PREFILL_ROWS * 48 * 65 * 4 };
            let pso = self.pso("loop_hid3", || _src.to_string(), "loop_hid3")?;
            p.enc.setComputePipelineState(&pso);
            set_view(p, x, 0); set_view(p, msg, 1); set_view(p, down, 2); set_view(p, pv, 3); set_u32(p, H as u32, 4);
            p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(48, t), size(256, 1));
            p.barrier();
            let pso = self.pso("loop_out3", || _src.to_string(), "loop_out3")?;
            p.enc.setComputePipelineState(&pso);
            set_view(p, x, 0); set_view(p, msg, 1); set_view(p, gain_forget, 2); set_view(p, pv, 3); set_view(p, out, 4);
            set_u32(p, H as u32, 5); set_f32(p, RMS_EPS, 6);
            p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(H.div_ceil(32), t), size(256, 1));
            return Ok(());
        }
        if t > 1 || std::env::var("BOZEN_INK_LOOP_V1").is_err() {
            assert!(rank <= 128 && 256 % rank == 0);
            if self.lc_part.is_none() { self.lc_part = Some(self.dev.alloc(4 * PREFILL_ROWS * 36 * 128 * 4)?); }
            let part = self.lc_part.clone().unwrap();
            let slot = self.lc_next; self.lc_next = (self.lc_next + 1) % 4;
            let pv = View { buf: &part, offset: slot * PREFILL_ROWS * 36 * 128 * 4 };
            let pso = self.pso("loop_hid", || _src.to_string(), "loop_hid")?;
            p.enc.setComputePipelineState(&pso);
            set_view(p, x, 0); set_view(p, msg, 1); set_view(p, down, 2); set_view(p, pv, 3);
            set_u32(p, H as u32, 4); set_u32(p, rank as u32, 5); set_f32(p, RMS_EPS, 6);
            p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(36, t), size(256, 1));
            p.barrier();
            let pso = self.pso("loop_out", || _src.to_string(), "loop_out")?;
            p.enc.setComputePipelineState(&pso);
            set_view(p, x, 0); set_view(p, msg, 1); set_view(p, gain_forget, 2); set_view(p, pv, 3); set_view(p, out, 4);
            set_u32(p, H as u32, 5); set_u32(p, rank as u32, 6);
            p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(H.div_ceil(256), t), size(256, 1));
            return Ok(());
        }
        let pso = self.pso(&format!("loop_ctl_{rank}"), || _src.to_string(), "loop_ctl")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, x, 0); set_view(p, msg, 1); set_view(p, down, 2); set_view(p, gain_forget, 3); set_view(p, out, 4);
        set_u32(p, H as u32, 5); set_u32(p, rank as u32, 6); set_f32(p, RMS_EPS, 7);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(1, 1), size(1024, 1));
        if dup("loop_ctl") { p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(1, 1), size(1024, 1)); }
        Ok(())
    }

    /// Raw byte copy (KV rows, prelude snapshot, conv state restore).
    pub fn copy8(&mut self, p: &Pass, src: View, dst: View, n: usize) -> Result<(), String> {
        let (_src, _psrc, _qsrc) = (self.srcs.main, self.srcs.prefill, self.srcs.qmv);
        let pso = self.pso("copy8", || _src.to_string(), "copy8")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, src, 0); set_view(p, dst, 1); set_u32(p, n as u32, 2);
        p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(n.div_ceil(16) * 16, 1), size(256, 1));
        if dup("copy8") { p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(n.div_ceil(16) * 16, 1), size(256, 1)); }
        Ok(())
    }

    /// Embedding gather with the 8-bit affine dequantization: `y = dequant(embed[ids])`.
    pub fn embed8(&mut self, p: &Pass, wt: &QWeight, ids: View, y: View, rows: usize) -> Result<(), String> {
        let (_src, _psrc, _qsrc) = (self.srcs.main, self.srcs.prefill, self.srcs.qmv);
        let pso = self.pso(&format!("embed8_{}_{}", wt.bits, wt.group_size), || _src.to_string(), "embed8")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, ids, 3); set_view(p, y, 4);
        set_view(p, wt.w, 0); set_view(p, wt.scales, 1); set_view(p, wt.biases, 2);
        set_u32(p, wt.k as u32, 5); set_u32(p, wt.group_size, 6);
        p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(rows * wt.k, 1), size(256, 1));
        if dup("embed8") { p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(rows * wt.k, 1), size(256, 1)); }
        Ok(())
    }

    /// RMSNorm with a weight (two bf16 roundings, MLX's `rms_norm`).
    pub fn rmsnorm(&mut self, p: &Pass, x: View, w: View, y: View, d: usize, rows: usize, eps: f32) -> Result<(), String> {
        let (_src, _psrc, _qsrc) = (self.srcs.main, self.srcs.prefill, self.srcs.qmv);
        let pso = self.pso("rmsnorm", || _src.to_string(), "rmsnorm")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, x, 0); set_view(p, w, 1); set_view(p, y, 2); set_u32(p, d as u32, 3); set_f32(p, eps, 4);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(rows, 1), size(1024, 1));
        if dup("rmsnorm") { p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(rows, 1), size(1024, 1)); }
        Ok(())
    }

    /// RMSNorm with a weight over an fp32 input row (the attention-residual mixer keeps fp32).
    pub fn rmsnorm_f32(&mut self, p: &Pass, x: View, w: View, y: View, d: usize, rows: usize, eps: f32) -> Result<(), String> {
        let (_src, _psrc, _qsrc) = (self.srcs.main, self.srcs.prefill, self.srcs.qmv);
        let pso = self.pso("rmsnorm_f32", || _src.to_string(), "rmsnorm_f32")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, x, 0); set_view(p, w, 1); set_view(p, y, 2); set_u32(p, d as u32, 3); set_f32(p, eps, 4);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(rows, 1), size(1024, 1));
        if dup("rmsnorm_f32") { p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(rows, 1), size(1024, 1)); }
        Ok(())
    }

    /// `out = bf16(x * sigmoid(gate))` for the attention output gate.
    pub fn gate_mul(&mut self, p: &Pass, x: View, gate: View, out: View, n: usize) -> Result<(), String> {
        let (_src, _psrc, _qsrc) = (self.srcs.main, self.srcs.prefill, self.srcs.qmv);
        let pso = self.pso("gate_mul", || _src.to_string(), "gate_mul")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, x, 0); set_view(p, gate, 1); set_view(p, out, 2); set_u32(p, n as u32, 3);
        p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(n, 1), size(256, 1));
        if dup("gate_mul") { p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(n, 1), size(256, 1)); }
        Ok(())
    }

    /// f32 -> bf16 for a row of values.
    pub fn cvt_bf16(&mut self, p: &Pass, x: View, y: View, n: usize) -> Result<(), String> {
        let (_src, _psrc, _qsrc) = (self.srcs.main, self.srcs.prefill, self.srcs.qmv);
        let pso = self.pso("cvt_bf16", || _src.to_string(), "cvt_bf16")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, x, 0); set_view(p, y, 1); set_u32(p, n as u32, 2);
        p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(n, 1), size(256, 1));
        if dup("cvt_bf16") { p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(n, 1), size(256, 1)); }
        Ok(())
    }

    /// `x *= s` (the full layers' log-tau scaling).
    pub fn mul_scalar(&mut self, p: &Pass, x: View, s: f32, n: usize) -> Result<(), String> {
        let (_src, _psrc, _qsrc) = (self.srcs.main, self.srcs.prefill, self.srcs.qmv);
        let pso = self.pso("mul_scalar", || _src.to_string(), "mul_scalar")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, x, 0); set_f32(p, s, 1); set_u32(p, n as u32, 2);
        p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(n, 1), size(256, 1));
        if dup("mul_scalar") { p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(n, 1), size(256, 1)); }
        Ok(())
    }

    /// Final logits: tanh(x / cap) * cap over the unpadded vocabulary.
    pub fn softcap_slice(&mut self, p: &Pass, x: View, y: View, n: usize) -> Result<(), String> {
        let (_src, _psrc, _qsrc) = (self.srcs.main, self.srcs.prefill, self.srcs.qmv);
        let pso = self.pso("softcap_slice", || _src.to_string(), "softcap_slice")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, x, 0); set_view(p, y, 1); set_u32(p, n as u32, 2); set_f32(p, LOGIT_SOFTCAP, 3);
        p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(n, 1), size(256, 1));
        if dup("softcap_slice") { p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(n, 1), size(256, 1)); }
        Ok(())
    }
}

/// DSpark block drafter (`mtp.safetensors`) and greedy-pick launchers.
impl Kernels {
    fn plain(&mut self, name: &str) -> Result<Pipeline, String> { let s = self.srcs.main; self.pso(name, || s.to_string(), name) }

    /// Tap mixes of rows [row0, row0 + n) for the 4 mix sets -> out [4][n][H]. `taps` [3][rs][H], `fin` [rs][H].
    #[allow(clippy::too_many_arguments)]
    pub fn ds_mix(&mut self, p: &Pass, taps: View, fin: View, alpha: View, w: View, out: View, rs: usize, row0: usize, n: usize) -> Result<(), String> {
        let pso = self.plain("ds_mix")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, taps, 0); set_view(p, fin, 1); set_view(p, alpha, 2); set_view(p, w, 3); set_view(p, out, 4);
        set_u32(p, H as u32, 5); set_u32(p, rs as u32, 6); set_u32(p, row0 as u32, 7); set_u32(p, n as u32, 8); set_f32(p, RMS_EPS, 9);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(n, 4), size(256, 1));
        Ok(())
    }
    /// Per-head RMSNorm (with `w`) and/or RoPE at pos0 + row, into dst rows (ring slot (pos0 + row) % ring when ring > 0).
    #[allow(clippy::too_many_arguments)]
    pub fn ds_prep(&mut self, p: &Pass, x: View, w: Option<View>, dst: View, heads: usize, rows: usize, pos0: usize, rope: bool, ring: usize, theta: f32) -> Result<(), String> {
        let pso = self.plain("ds_prep")?;
        p.enc.setComputePipelineState(&pso);
        let flags = w.is_some() as u32 | ((rope as u32) << 1);
        set_view(p, x, 0); set_view(p, w.unwrap_or(x), 1); set_view(p, dst, 2);
        set_u32(p, heads as u32, 3); set_u32(p, pos0 as u32, 4); set_u32(p, flags, 5); set_u32(p, ring as u32, 6);
        set_f32(p, RMS_EPS, 7); set_f32(p, theta.ln(), 8);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(heads, rows), size(64, 1));
        Ok(())
    }
    /// Block attention of 8 rows x 24 heads over `nring` ring keys (positions start..) plus the 8 block keys -> out [8][3072].
    #[allow(clippy::too_many_arguments)]
    pub fn ds_attn(&mut self, p: &Pass, q: View, rk: View, rv: View, bk: View, bv: View, part: View, out: View,
                   nring: usize, start: usize, ring: usize, ns: usize) -> Result<(), String> {
        let pso = self.plain("ds_attn")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, q, 0); set_view(p, rk, 1); set_view(p, rv, 2); set_view(p, bk, 3); set_view(p, bv, 4); set_view(p, part, 5);
        set_u32(p, nring as u32, 6); set_u32(p, start as u32, 7); set_u32(p, ring as u32, 8); set_u32(p, ns as u32, 9);
        set_f32(p, (HEAD_DIM as f32).sqrt().recip(), 10);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(KV_HEADS, ns), size(256, 1));
        p.barrier();
        let pso = self.plain("ds_attn_combine")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, part, 0); set_view(p, out, 1); set_u32(p, ns as u32, 2);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(HEADS, 8), size(32, 1));
        Ok(())
    }
    pub fn ds_add(&mut self, p: &Pass, a: View, b: View, y: View, n: usize) -> Result<(), String> {
        let pso = self.plain("ds_add")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, a, 0); set_view(p, b, 1); set_view(p, y, 2); set_u32(p, n as u32, 3);
        p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(n, 1), size(256, 1));
        Ok(())
    }
    pub fn ds_silu_mul(&mut self, p: &Pass, g: View, u: View, y: View, n: usize) -> Result<(), String> {
        let pso = self.plain("ds_silu_mul")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, g, 0); set_view(p, u, 1); set_view(p, y, 2); set_u32(p, n as u32, 3);
        p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(n, 1), size(256, 1));
        Ok(())
    }
    /// One Markov step: proj from [state | w1[prev] | hid[step] | rowsf] (prev = argmax of `parts`, or `anchor` at step 0),
    /// then the folded vocabulary bias + base logits -> per-1024 argmax partials (and `qlog` f32 logits when given).
    /// Sampled draft steps: `samp` = (temp, top_p, top_k <= 32, seed, candidate values [np * k] f32, cidx [64], cval [64],
    /// qid [steps][64], qp [steps][64], candidate ids [np * k]).
    #[allow(clippy::too_many_arguments)]
    pub fn mk_step(&mut self, p: &Pass, state: View, w1: View, hid: View, rowsf: View, rw: View, rb: View, parts: View, tokens: View,
                   proj: View, fold: View, base: View, samp: Option<(f32, f32, usize, u32, View, View, View, View, View, View)>, anchor: u32, step: usize, cap: f32,
                   nv: usize, vmap: Option<View>) -> Result<(), String> {
        let np = nv.div_ceil(1024);
        let qlog = samp.map(|s| s.4);
        let pso = self.plain("mk_proj")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, state, 0); set_view(p, w1, 1); set_view(p, hid, 2); set_view(p, rowsf, 3); set_view(p, rw, 4); set_view(p, rb, 5);
        set_view(p, parts, 6); set_view(p, tokens, 7); set_view(p, proj, 8);
        set_u32(p, np as u32, 9); set_u32(p, anchor, 10); set_u32(p, step as u32, 11); set_u32(p, H as u32, 12); set_u32(p, samp.is_some() as u32, 13);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(768 / 8, 1), size(256, 1));
        p.barrier();
        let pso = self.plain("mk_logits")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, proj, 0); set_view(p, state, 1); set_view(p, fold, 2); set_view(p, base, 3); set_view(p, parts, 4);
        set_view(p, qlog.unwrap_or(base), 5);
        set_u32(p, nv as u32, 6); set_u32(p, if vmap.is_some() { nv } else { UNPADDED_VOCAB } as u32, 7); set_f32(p, cap, 8); set_u32(p, qlog.is_some() as u32, 9);
        set_view(p, vmap.unwrap_or(base), 12); set_u32(p, vmap.is_some() as u32, 13);
        // sampled: per-threadgroup top-k candidates (values into qlog [np][kk], ids into the cid buffer = samp.9)
        let ck = samp.map_or(0, |s| s.2);
        set_u32(p, ck as u32, 10); set_view(p, samp.map_or(base, |s| s.9), 11);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(np, 1), size(256, 1));
        p.barrier();
        if let Some((temp, top_p, kk, seed, ql, ci, cv, qid, qp, cidb)) = samp {
            self.topk_rows(p, ql, ci, cv, np * kk, kk, 1, true)?;
            p.barrier();
            let pso = self.plain("ink_draft_pick")?;
            p.enc.setComputePipelineState(&pso);
            set_view(p, ci, 0); set_view(p, cv, 1); set_view(p, tokens, 2); set_view(p, qid, 3); set_view(p, qp, 4);
            set_u32(p, kk as u32, 5); set_f32(p, temp, 6); set_f32(p, top_p, 7); set_u32(p, seed, 8); set_u32(p, step as u32, 9);
            set_view(p, cidb, 10); set_u32(p, 1, 11);
            p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(1, 1), size(1, 1));
            p.barrier();
        }
        Ok(())
    }
    /// Top-`kk` candidates (sorted descending, ties lower index first) of `rows` rows of `n` values (f32 or bf16).
    #[allow(clippy::too_many_arguments)]
    pub fn topk_rows(&mut self, p: &Pass, x: View, cidx: View, cval: View, n: usize, kk: usize, rows: usize, f32_in: bool) -> Result<(), String> {
        assert!(kk >= 1 && kk <= 64);
        let pso = self.plain(if f32_in { "ink_topk_f" } else { "ink_topk_bf" })?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, x, 0); set_view(p, cidx, 1); set_view(p, cval, 2); set_u32(p, n as u32, 3); set_u32(p, kk as u32, 4);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(rows, 1), size(1024, 1));
        Ok(())
    }
    /// The last step's pick -> tokens[step].
    pub fn mk_final(&mut self, p: &Pass, parts: View, tokens: View, step: usize, nv: usize) -> Result<(), String> {
        let pso = self.plain("mk_final")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, parts, 0); set_view(p, tokens, 1); set_u32(p, nv.div_ceil(1024) as u32, 2); set_u32(p, step as u32, 3);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(1, 1), size(256, 1));
        Ok(())
    }
    /// Greedy pick of each of `rows` rows [rows][n] bf16 -> out[row] u32.
    pub fn argmax_rows(&mut self, p: &Pass, x: View, out: View, n: usize, rows: usize) -> Result<(), String> {
        let pso = self.plain("argmax_rows")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, x, 0); set_view(p, out, 1); set_u32(p, n as u32, 2);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(rows, 1), size(1024, 1));
        Ok(())
    }
}

/// Fused attention-head preparation (Inkling).
impl Kernels {
    /// K/V short convs + K clip / V norm, written to the KV cache rows pos0.. (state in place; snapshots when snap is Some).
    /// `w` = (k_conv [c][4], v_conv [c][4]) for local layers, or (k_static [4][c], v_static [4][c]) with `dynw` = (dyn k, dyn v).
    #[allow(clippy::too_many_arguments)]
    pub fn kv_prep(&mut self, p: &Pass, xk: View, xv: View, stk: View, stv: View, w: (View, View), dynw: Option<(View, View)>,
                   kc: View, vc: View, snap: Option<(View, View, usize)>, t: usize, pos0: usize, thr: f32) -> Result<(), String> {
        let pso = self.plain("kv_prep")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, xk, 0); set_view(p, xv, 1); set_view(p, stk, 2); set_view(p, stv, 3); set_view(p, w.0, 4); set_view(p, w.1, 5);
        set_view(p, dynw.map_or(xk, |d| d.0), 6); set_view(p, dynw.map_or(xv, |d| d.1), 7); set_view(p, kc, 8); set_view(p, vc, 9);
        set_view(p, snap.map_or(stk, |s| s.0), 10); set_view(p, snap.map_or(stv, |s| s.1), 11);
        set_u32(p, t as u32, 12); set_u32(p, pos0 as u32, 13); set_u32(p, dynw.is_some() as u32, 14); set_u32(p, snap.map_or(0, |s| s.2) as u32, 15);
        set_f32(p, thr, 16); set_f32(p, RMS_EPS, 17); set_u32(p, self.kmask, 18);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(16, 1), size(128, 1));
        Ok(())
    }
    /// Query clip (with its per-head scale) and the relative heads' clip + band rows.
    #[allow(clippy::too_many_arguments)]
    pub fn qr_prep(&mut self, p: &Pass, pq: View, qs: View, q2: View, pr: View, rs: View, proj: View, band: View, t: usize, ext: usize, thr: f32, rthr: f32) -> Result<(), String> {
        let pso = self.plain("qr_prep")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, pq, 0); set_view(p, qs, 1); set_view(p, q2, 2); set_view(p, pr, 3); set_view(p, rs, 4); set_view(p, proj, 5); set_view(p, band, 6);
        set_u32(p, t as u32, 7); set_u32(p, ext as u32, 8); set_f32(p, thr, 9); set_f32(p, rthr, 10);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(48, t), size(128, 1));
        Ok(())
    }
}


/// Prefill GEMMs (tensor units): 8-bit trunk projections and grouped routed experts over large row chunks.
impl Kernels {
    /// y[m][n] = x[m] . dequant8(W[n]) for m rows (aligned 8-bit g64 weights; any n).
    pub fn qgemm(&mut self, p: &Pass, wt: &QWeight, m: usize, x: View, y: View) -> Result<(), String> {
        let (_src, _psrc, _qsrc) = (self.srcs.main, self.srcs.prefill, self.srcs.qmv);
        let (n, k) = (wt.n, wt.k);
        assert!(wt.bits == 8 && wt.group_size == 64 && wt.w.offset % 16 == 0 && k % 64 == 0, "qgemm needs aligned 8-bit g64");
        if std::env::var("BOZEN_INK_QGEMM_BIG").is_err() {
            // register-fragment tiles (the expert kernel's MODE 2): 64 x 64 x 64, 2 x 2 simdgroups
            let pso = self.pso("ink_moe_tgp_2_64_64_64_2_2_0", || format!("#define MOETGP 1\n#define EPI 0\n#define MODE 2\n#define QT_BM 64\n#define QT_BN 64\n#define QT_BK 64\n#define QT_WM 2\n#define QT_WN 2\n#define SG 4\n{_psrc}"), "ink_moe_tgp")?;
            p.enc.setComputePipelineState(&pso);
            set_view(p, x, 0); set_view(p, wt.w, 1); set_view(p, wt.scales, 2); set_view(p, wt.scales, 3); set_view(p, wt.scales, 4); set_view(p, wt.scales, 5);
            set_view(p, y, 6); set_u32(p, n as u32, 7); set_u32(p, k as u32, 8); set_view(p, wt.scales, 9); set_f32(p, 0.0, 10); set_f32(p, 0.0, 11);
            set_view(p, wt.biases, 12); set_u32(p, m as u32, 13);
            p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(n.div_ceil(64), m.div_ceil(64)), size(128, 1));
            return Ok(());
        }
        let bm = if m <= 64 { 64 } else if m <= 128 { 128 } else { 256 };
        let bk = if k % 256 == 0 { 256 } else if k % 128 == 0 { 128 } else { 64 };
        let (bn, sg) = (64usize, 8usize);
        let pso = self.pso(&format!("ink_qgemm_{bm}_{bn}_{bk}_{sg}"),
                           || format!("#define QGEMM 1\n#define BM {bm}\n#define BN {bn}\n#define BK {bk}\n#define SG {sg}\n{_psrc}"), "ink_qgemm")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, x, 0); set_view(p, wt.w, 1); set_view(p, wt.scales, 2); set_view(p, wt.biases, 3); set_view(p, y, 4);
        set_u32(p, m as u32, 5); set_u32(p, n as u32, 6); set_u32(p, k as u32, 7);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(n.div_ceil(bn), m.div_ceil(bm)), size(sg * 32, 1));
        Ok(())
    }

    /// Routed experts of `t` rows (t <= PREFILL_ROWS) as grouped GEMMs: plan -> gather rows by expert -> gate/up GEMM ->
    /// activation -> down GEMM -> scatter to `route` [t][topk][H] (the combine is fused into the MLP conv).
    #[allow(clippy::too_many_arguments)]
    pub fn moe_prefill(&mut self, p: &Pass, fmt: ExpertFmt, x: View, w13: View, s13: View, g13: Option<View>, w2: View, s2: View, g2: Option<View>,
                       inds: View, route: View, t: usize, inter: usize, topk: usize, experts: usize, gate_cap: f32, up_cap: f32) -> Result<(), String> {
        let (_src, _psrc, _qsrc) = (self.srcs.main, self.srcs.prefill, self.srcs.qmv);
        assert!(t <= PREFILL_ROWS && experts <= 512 && w13.offset % 16 == 0 && w2.offset % 16 == 0);
        let pairs = t * topk;
        if self.pf_moe.is_none() {
            let pmax = PREFILL_ROWS * topk;
            self.pf_moe = Some((self.dev.alloc(512 * 4)?, self.dev.alloc(512 * 4)?, self.dev.alloc(pmax * 4)?,
                                self.dev.alloc(pmax * H * 2)?, self.dev.alloc(pmax * 2 * inter * 2)?, self.dev.alloc(pmax * inter * 2)?));
        }
        let (cnt, off, list, xg, gu, act) = self.pf_moe.clone().unwrap();
        let mode = fmt.mode();
        // dev probe: BOZEN_INK_MOEP_SKIP=plan,gather,gu,act,down,scatter
        let skp = |n: &str| std::env::var("BOZEN_INK_MOEP_SKIP").map_or(false, |v| v.split(',').any(|x| x == n));
        let aux = |s: &mut Self, name: &str| s.pso(&format!("{name}_aux"), || format!("#define MOEAUX 1\n#define SG 1\n{_psrc}"), name);
        if !skp("plan") {
        let pso = aux(self, "ink_moe_plan")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, inds, 0); set_view(p, View::new(&cnt), 1); set_view(p, View::new(&off), 2); set_view(p, View::new(&list), 3);
        set_u32(p, pairs as u32, 4); set_u32(p, experts as u32, 5);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(1, 1), size(1024, 1));
        }
        p.barrier();
        // tile rows by the mean rows per expert
        let env = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<usize>().ok());
        let bm = env("INK_MG_BM").unwrap_or(if pairs / experts <= 48 { 64 } else { 128 });
        let fuse = std::env::var("BOZEN_INK_MOE_NOEPI").is_err();
        let gemm = |s: &mut Self, a: View, w: View, sc: View, g: Option<View>, c: View, n: usize, k: usize, epi: u32| -> Result<(), String> {
            let bk = env("INK_MG_BK").filter(|b| k % b == 0).unwrap_or(if k % 256 == 0 { 256 } else { 128 });
            let (bn, sg) = (env("INK_MG_BN").unwrap_or(64), env("INK_MG_SG").unwrap_or(8));
            let pso = s.pso(&format!("ink_moe_gemm_{mode}_{bm}_{bn}_{bk}_{sg}_{epi}"),
                            || format!("#define MOEGEMM 1\n#define EPI {epi}\n#define MODE {mode}\n#define BM {bm}\n#define BN {bn}\n#define BK {bk}\n#define SG {sg}\n{_psrc}"), "ink_moe_gemm")?;
            p.enc.setComputePipelineState(&pso);
            set_view(p, a, 0); set_view(p, w, 1); set_view(p, sc, 2); set_view(p, g.unwrap_or(sc), 3);
            set_view(p, View::new(&cnt), 4); set_view(p, View::new(&off), 5); set_view(p, c, 6); set_u32(p, n as u32, 7); set_u32(p, k as u32, 8);
            set_view(p, View::new(&list), 9); set_f32(p, gate_cap, 10); set_f32(p, up_cap, 11);
            p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(MTLSize { width: n / bn, height: t.div_ceil(bm), depth: experts }, size(sg * 32, 1));
            Ok(())
        };
        // register-fragment tiles (default; BOZEN_INK_MOE_BIGTILE=1: the one-matmul2d tile kernel)
        if fuse && std::env::var("BOZEN_INK_MOE_BIGTILE").is_err() {
            let tgp = |s: &mut Self, a: View, w: View, sc: View, g: Option<View>, c: View, n: usize, k: usize, epi: u32, ga: usize| -> Result<(), String> {
                let (tbm, tbn, tbk) = (env("INK_TG_BM").unwrap_or(64), env("INK_TG_BN").unwrap_or(64), env("INK_TG_BK").unwrap_or(64));
                let (wm, wn) = (env("INK_TG_WM").unwrap_or(2), env("INK_TG_WN").unwrap_or(2));
                let dd = std::env::var("INK_TG_DEFS").unwrap_or_default().replace(';', "\n");
                let pso = s.pso(&format!("ink_moe_tgp_{mode}_{tbm}_{tbn}_{tbk}_{wm}_{wn}_{epi}_{ga}_{dd}"),
                                || format!("{dd}\n#define GATHER_A {ga}\n#define MOETGP 1\n#define EPI {epi}\n#define MODE {mode}\n#define QT_BM {tbm}\n#define QT_BN {tbn}\n#define QT_BK {tbk}\n#define QT_WM {wm}\n#define QT_WN {wn}\n#define SG {}\n{_psrc}", wm * wn), "ink_moe_tgp")?;
                p.enc.setComputePipelineState(&pso);
                set_view(p, a, 0); set_view(p, w, 1); set_view(p, sc, 2); set_view(p, g.unwrap_or(sc), 3);
                set_view(p, View::new(&cnt), 4); set_view(p, View::new(&off), 5); set_view(p, c, 6); set_u32(p, n as u32, 7); set_u32(p, k as u32, 8);
                set_view(p, View::new(&list), 9); set_f32(p, gate_cap, 10); set_f32(p, up_cap, 11); set_view(p, sc, 12); set_u32(p, 0, 13);
                p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(MTLSize { width: n / tbn, height: t.div_ceil(tbm), depth: experts }, size(wm * wn * 32, 1));
                Ok(())
            };
            // gate / up reads the routed rows straight from x through the plan's list (no gather)
            if !skp("gu") { tgp(self, x, w13, s13, g13, View::new(&act), 2 * inter, H, 1, topk)?; }
            p.barrier();
            if !skp("down") { tgp(self, View::new(&act), w2, s2, g2, route, H, inter, 2, 0)?; }
            return Ok(());
        }
        if !skp("gather") {
        let pso = aux(self, "ink_moe_gather")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, x, 0); set_view(p, View::new(&list), 1); set_view(p, View::new(&xg), 2);
        set_u32(p, pairs as u32, 3); set_u32(p, H as u32, 4); set_u32(p, topk as u32, 5);
        p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(pairs * H / 8, 1), size(256, 1));
        }
        p.barrier();
        if fuse {
            // gate/up GEMM with the activation in its epilogue; down GEMM scattering to (row, slot) order
            if !skp("gu") { gemm(self, View::new(&xg), w13, s13, g13, View::new(&act), 2 * inter, H, 1)?; }
            p.barrier();
            if !skp("down") { gemm(self, View::new(&act), w2, s2, g2, route, H, inter, 2)?; }
            return Ok(());
        }
        if !skp("gu") { gemm(self, View::new(&xg), w13, s13, g13, View::new(&gu), 2 * inter, H, 0)?; }
        p.barrier();
        if !skp("act") {
        let pso = aux(self, "ink_moe_act")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, View::new(&gu), 0); set_view(p, View::new(&act), 1); set_u32(p, pairs as u32, 2); set_u32(p, inter as u32, 3);
        set_f32(p, gate_cap, 4); set_f32(p, up_cap, 5);
        p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(pairs * inter, 1), size(256, 1));
        }
        p.barrier();
        if !skp("down") { gemm(self, View::new(&act), w2, s2, g2, View::new(&xg), H, inter, 0)?; }
        p.barrier();
        if skp("scatter") { return Ok(()); }
        let pso = aux(self, "ink_moe_scatter")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, View::new(&xg), 0); set_view(p, View::new(&list), 1); set_view(p, route, 2); set_u32(p, pairs as u32, 3); set_u32(p, H as u32, 4);
        p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(pairs * H / 4, 1), size(256, 1));
        Ok(())
    }
}

impl Kernels {
    /// Prefill flash attention of a `t`-row chunk at positions pos0.. (gated output into `out` [t][3072]).
    #[allow(clippy::too_many_arguments)]
    pub fn attn_flash(&mut self, p: &Pass, q: View, kc: View, vc: View, band: View, sink: View, gate: View, out: View,
                      t: usize, pos0: usize, sliding: usize, alpha: f32, floor: f32, ext: usize) -> Result<(), String> {
        let (_src, _psrc, _qsrc) = (self.srcs.main, self.srcs.prefill, self.srcs.qmv);
        if std::env::var("BOZEN_INK_FLASH_V1").is_err() {
            // register-resident kernel (4 simdgroups x 16 rows x 128 dims)
            let g = if std::env::var("BOZEN_INK_FA_GQA3").is_ok() { 3usize } else { 1 };
            let fd = std::env::var("INK_FA_DEFS").unwrap_or_default().replace(';', "\n");
            let pso = self.pso(&format!("ink_fa_{g}_{fd}"), || format!("{fd}\n#define FA2 1\n#define SG 4\n#define FA_GQA {g}\n{_psrc}"), "ink_fa")?;
            p.enc.setComputePipelineState(&pso);
            set_view(p, q, 0); set_view(p, kc, 1); set_view(p, vc, 2); set_view(p, band, 3); set_view(p, sink, 4); set_view(p, gate, 5); set_view(p, out, 6);
            set_u32(p, t as u32, 7); set_u32(p, pos0 as u32, 8); set_u32(p, sliding as u32, 9); set_f32(p, alpha, 10); set_f32(p, floor, 11);
            set_f32(p, (HEAD_DIM as f32).sqrt().recip(), 12); set_u32(p, ext as u32, 13); set_u32(p, self.kmask, 14);
            p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(HEADS / g, t.div_ceil(64)), size(128 * g, 1));
            return Ok(());
        }
        let (bq, bkv, sg) = (64usize, 64usize, 8usize);
        let pso = self.pso(&format!("ink_attn_flash_{bq}_{bkv}_{sg}"),
                           || format!("#define FLASH 1\n#define BQ {bq}\n#define BKV {bkv}\n#define SG {sg}\n{_psrc}"), "ink_attn_flash")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, q, 0); set_view(p, kc, 1); set_view(p, vc, 2); set_view(p, band, 3); set_view(p, sink, 4); set_view(p, gate, 5); set_view(p, out, 6);
        set_u32(p, t as u32, 7); set_u32(p, pos0 as u32, 8); set_u32(p, sliding as u32, 9); set_f32(p, alpha, 10); set_f32(p, floor, 11);
        set_f32(p, (HEAD_DIM as f32).sqrt().recip(), 12); set_u32(p, ext as u32, 13);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(t.div_ceil(bq), HEADS), size(sg * 32, 1));
        Ok(())
    }
}

impl Kernels {
    /// K clip / V norm of `t` conv-output rows into the KV cache rows pos0.. (parallel over rows; prefill chunks).
    pub fn kv_post(&mut self, p: &Pass, ck: View, cv: View, kc: View, vc: View, t: usize, pos0: usize, thr: f32) -> Result<(), String> {
        let pso = self.plain("kv_post")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, ck, 0); set_view(p, cv, 1); set_view(p, kc, 2); set_view(p, vc, 3); set_u32(p, pos0 as u32, 4); set_f32(p, thr, 5); set_f32(p, RMS_EPS, 6); set_u32(p, self.kmask, 7);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(16, t), size(128, 1));
        Ok(())
    }
}

impl Kernels {
    /// x[rows[i]] = feat[fidx[i]] for n rows of H.
    pub fn scatter_rows(&mut self, p: &Pass, feat: View, fidx: View, rows: View, x: View, n: usize) -> Result<(), String> {
        let pso = self.plain("scatter_rows")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, feat, 0); set_view(p, fidx, 1); set_view(p, rows, 2); set_view(p, x, 3); set_u32(p, H as u32, 4);
        p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(H, n), size(256, 1));
        Ok(())
    }
}
