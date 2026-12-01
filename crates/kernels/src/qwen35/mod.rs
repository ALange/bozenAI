//! Qwen3.5 (Qwen3.8-27B, dense bf16 backbone with gated-delta-net layers) kernel set.
//! Self-contained: every `.metal` here belongs to this architecture only.
use super::*;

/// One complete set of shader sources plus its pipeline namespace: `qwen35` (single-user) or `qwen35_b` (`--concurrency`,
/// own copies under `qwen35_batch/msl/`). Batch tuning can never change a single-user pipeline.
pub struct Srcs {
    pub ns: &'static str,
    qmv: &'static str,
    qgemm: &'static str,
    qverify: &'static str,
    norm: &'static str,
    mlp: &'static str,
    attn: &'static str,
    flash: &'static str,
    gdn: &'static str,
    gdnpipe: &'static str,
    misc: &'static str,
    densea8f: &'static str,
    densea8f_aq: &'static str,
}
pub static SINGLE: Srcs = Srcs {
    ns: "qwen35",
    qmv: include_str!("msl/qmv.metal"),
    qgemm: include_str!("msl/qgemm.metal"),
    qverify: include_str!("msl/qverify.metal"),
    norm: include_str!("msl/norm.metal"),
    mlp: include_str!("msl/mlp.metal"),
    attn: include_str!("msl/attn.metal"),
    flash: include_str!("msl/attn_flash.metal"),
    gdn: include_str!("msl/gdn.metal"),
    gdnpipe: include_str!("msl/gdn_pipe.metal"),
    misc: include_str!("msl/misc.metal"),
    densea8f: include_str!("msl/dense_a8f.metal"),
    densea8f_aq: concat!("#define BITS 4\n#define GS 64\n#define RB 1\n", include_str!("msl/dense_a8f.metal")),
};
pub static BATCH: Srcs = Srcs {
    ns: "qwen35_b",
    qmv: include_str!("../qwen35_batch/msl/qmv.metal"),
    qgemm: include_str!("../qwen35_batch/msl/qgemm.metal"),
    qverify: include_str!("../qwen35_batch/msl/qverify.metal"),
    norm: include_str!("../qwen35_batch/msl/norm.metal"),
    mlp: include_str!("../qwen35_batch/msl/mlp.metal"),
    attn: include_str!("../qwen35_batch/msl/attn.metal"),
    flash: include_str!("../qwen35_batch/msl/attn_flash.metal"),
    gdn: include_str!("../qwen35_batch/msl/gdn.metal"),
    gdnpipe: include_str!("../qwen35_batch/msl/gdn_pipe.metal"),
    misc: include_str!("../qwen35_batch/msl/misc.metal"),
    densea8f: include_str!("../qwen35_batch/msl/dense_a8f.metal"),
    densea8f_aq: concat!("#define BITS 4\n#define GS 64\n#define RB 1\n", include_str!("../qwen35_batch/msl/dense_a8f.metal")),
};
/// Image requests (M-RoPE positions + decode delta, image feature scatter): `qwen35_vlm/msl`.
pub static VISION: Srcs = Srcs {
    ns: "qwen35_v",
    qmv: include_str!("../qwen35_vlm/msl/qmv.metal"),
    qgemm: include_str!("../qwen35_vlm/msl/qgemm.metal"),
    qverify: include_str!("../qwen35_vlm/msl/qverify.metal"),
    norm: include_str!("../qwen35_vlm/msl/norm.metal"),
    mlp: include_str!("../qwen35_vlm/msl/mlp.metal"),
    attn: include_str!("../qwen35_vlm/msl/attn.metal"),
    flash: include_str!("../qwen35_vlm/msl/attn_flash.metal"),
    gdn: include_str!("../qwen35_vlm/msl/gdn.metal"),
    gdnpipe: include_str!("../qwen35_vlm/msl/gdn_pipe.metal"),
    misc: include_str!("../qwen35_vlm/msl/misc.metal"),
    densea8f: include_str!("../qwen35_vlm/msl/dense_a8f.metal"),
    densea8f_aq: concat!("#define BITS 4\n#define GS 64\n#define RB 1\n", include_str!("../qwen35_vlm/msl/dense_a8f.metal")),
};

/// act_quant needs no tile defines; any valid instantiation of the file works

/// qmv launch geometry: `rt` output rows per threadgroup, `nsg` simdgroups splitting K.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QmvCfg { pub rt: usize, pub nsg: usize }

/// Tuned on this machine (M5 Ultra, ~1.2 TB/s) with `bozenai q35-bench-qmv`: every projection of this model is K >= 5120,
/// so the weight row is long enough that splitting K over 4 simdgroups wins; one output row per threadgroup is always
/// best except for the tiny 48-row GDN gate projections, where latency dominates and 2 rows / 8 simdgroups win.
/// Measured weight-read bandwidth with these settings: 910-1174 GB/s (78-98 % of peak).
pub fn default_qmv_cfg(n: usize, k: usize) -> QmvCfg {
    let (rt, mut nsg) = if n < 512 { (2, 8) } else if n < 4096 { (1, 2) } else { (1, 4) };
    let cap = (k / 512).max(1);          // lane-steps of 16 values per simdgroup
    while nsg > cap { nsg /= 2; }
    QmvCfg { rt, nsg }
}

pub use default_qmv_cfg as qmv_cfg_default;

/// Geometry of the multi-row matvec (`qmv_mt`, 2..=8 rows). Swept per real shape with `QMT_SWEEP=1 q35-bench-qverify`
/// (2-5 rows): two output rows per simdgroup share each loaded activation chunk, which the 1-row geometry re-loads per
/// output row; `rt=2, nsg=4` is best or within noise everywhere, `rt=4` wins on the widest matrices (MLP gate/up, lm_head)
/// from 4 rows. 1.15-1.4x per projection at 3-5 rows. `rt * m <= 32` (one lane per (row, input) in the final reduction).
pub fn mt_qmv_cfg(n: usize, k: usize, m: usize) -> QmvCfg {
    if !(2..=8).contains(&m) || n < 4096 || std::env::var("Q35_QMT_OLD").is_ok() { return default_qmv_cfg(n, k); }
    let rt = if n >= 16384 && m >= 4 { 4 } else { 2 };
    let mut nsg = 4;
    while nsg > (k / 512).max(1) { nsg /= 2; }
    QmvCfg { rt: rt.min(32 / m), nsg }
}

/// Attention geometry of this kernel set (GQA 24 query / 4 kv heads, head_dim 256).
pub const NQ: usize = 24;
pub const NKV: usize = 4;

/// Prefill GEMM tile: `bm` activation rows x `bn` output columns x `bk` K step, `sg` simdgroups.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QGemmCfg { pub bm: usize, pub bn: usize, pub bk: usize, pub sg: usize }

pub struct Kernels {
    pub dev: Device,
    s: &'static Srcs,
    rope: Option<(Buffer, Buffer)>,
    /// batch set: the table bound when no sequence table is set (text sequences)
    null_rope: Option<(Buffer, Buffer)>,
    cache: HashMap<String, Pipeline>,
    /// split-K partials for `qverify` (fp32 [splits][m][n]), allocated once on first use (m <= 8, n <= VOCAB).
    qpart: Option<Buffer>,
    qnpart: Option<Buffer>,
    /// tile-repacked copies of the verify-path weights (`pack_verify`): key (weight buffer GPU address, offset) ->
    /// (arena index, codes offset, scales offset, biases offset)
    packed: HashMap<Vec<(u64, usize)>, (usize, usize, usize, usize)>,
    packed_bufs: Vec<Buffer>,
    xsum: Option<Buffer>,
    /// INT8-prefill (scale, bias) tables per weight, keyed by the scales' (buffer address, offset); built on first use
    a8meta: HashMap<(usize, usize), Buffer>,
}

/// Largest vocabulary of this architecture (sizes the split-K partial buffer once).
pub const VOCAB: usize = 248320;
pub const QPART_SPLITS: usize = 8;
pub const QPART_ROWS: usize = 8;
/// fp32 split-K partial capacity of `qvnax` (elements): ksplit * rows * N, max over the 27B shapes is 34 * 5 * 5120.
pub const QN_PART_ELEMS: usize = 4 << 20;

/// The batch set's M-RoPE table for text sequences: no prompt table (meta = [0, 0]), so every position is `slot + 0`
/// (exactly the plain rotary position).
fn null_rope(dev: &Device) -> Option<(Buffer, Buffer)> {
    Some((dev.buffer_from_bytes(&[0u8; 12]).ok()?, dev.buffer_from_bytes(&[0u8; 8]).ok()?))
}

impl Kernels {
    pub fn new(dev: Device) -> Self { Self::with_srcs(dev, &SINGLE) }
    /// The concurrency kernel set (separate sources and pipelines).
    pub fn new_batch(dev: Device) -> Self { Self::with_srcs(dev, &BATCH) }
    pub fn is_batch(&self) -> bool { std::ptr::eq(self.s, &BATCH) }
    /// The vision-request kernel set (separate sources and pipelines; M-RoPE).
    pub fn new_vision(dev: Device) -> Self { Self::with_srcs(dev, &VISION) }
    pub fn is_vision(&self) -> bool { std::ptr::eq(self.s, &VISION) }
    /// M-RoPE inputs of the current sequence (vision set only): per-slot (t, h, w) positions [len][3] i32 and meta [len, delta].
    pub fn set_rope(&mut self, tab: Option<(Buffer, Buffer)>) { self.rope = tab; }
    /// hidden[pos[i] - base][:] = feat[i][:] (image features replace the embedded pad tokens)
    pub fn vision_scatter(&mut self, p: &Pass, rows: usize, h: usize, base: usize, feat: View, pos: View, hidden: View) -> Result<(), String> {
        assert!(self.is_vision());
        let pso = self.pso("vision_scatter", self.s.misc, "vision_scatter")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, feat, 0); set_view(p, pos, 1); set_view(p, hidden, 2); set_u32(p, h as u32, 3); set_u32(p, 1, 4); set_u32(p, base as u32, 5);
        p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(h, rows), size(256, 1));
        Ok(())
    }
    /// Share another instance's tile-repacked verify weights (`pack_verify`): same buffers, no copy.
    pub fn share_packed(&mut self, other: &Kernels) { self.packed = other.packed.clone(); self.packed_bufs = other.packed_bufs.clone(); }
    fn with_srcs(dev: Device, s: &'static Srcs) -> Self { let null_rope = if std::ptr::eq(s, &BATCH) { null_rope(&dev) } else { None }; Self { dev, s, rope: None, null_rope, cache: HashMap::new(), qpart: None, qnpart: None, packed: HashMap::new(), packed_bufs: Vec::new(), xsum: None, a8meta: HashMap::new() } }

    fn pso(&mut self, key: &str, src: &str, func: &str) -> Result<Pipeline, String> {
        pipeline(&self.dev, &mut self.cache, format!("{}/{key}", self.s.ns), src, func)
    }

    pub fn begin(&self) -> Result<Pass, String> { super::begin(&self.dev) }

    /// y[m,n] = x[m,:] . dequant(W[n,:])  (bf16 in/out, fp32 accumulate)
    pub fn qmv(&mut self, p: &Pass, wt: &QWeight, m: usize, x: View, y: View) -> Result<(), String> {
        self.qmv_cfg(p, mt_qmv_cfg(wt.n, wt.k, m), wt, m, x, y)
    }

    pub fn qmv_cfg(&mut self, p: &Pass, cfg: QmvCfg, wt: &QWeight, m: usize, x: View, y: View) -> Result<(), String> {
        let (bits, gs, n, k) = (wt.bits, wt.group_size, wt.n, wt.k);
        assert!(bits == 4 || bits == 6 || bits == 8, "bits {bits}");
        assert!(k % 16 == 0 && k % gs as usize == 0);
        let mt = if m >= 2 && m <= 8 { m } else { 1 };
        let src = format!("#define BITS {bits}\n#define GS {gs}\n#define RT {}\n#define NSG {}\n#define MT {mt}\n{}", cfg.rt, cfg.nsg, self.s.qmv);
        let pso = self.pso(&format!("qmv_{}_{}_{}_{}_{}_{}", if mt > 1 { "mt" } else { "x" }, bits, gs, cfg.rt, cfg.nsg, mt), &src, if mt > 1 { "qmv_mt" } else { "qmv" })?;
        p.enc.setComputePipelineState(&pso);
        set_wview(p, wt, 1); set_view(p, x, 0); set_view(p, wt.scales, 2); set_view(p, wt.biases, 3); set_view(p, y, 4);
        set_u32(p, n as u32, 5); set_u32(p, k as u32, 6); set_u32(p, (wt.w.offset as u32 & 3) * 8, 7);
        let rows_y = if mt > 1 { 1 } else { m };
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(n.div_ceil(cfg.rt), rows_y), size(cfg.nsg * 32, 1));
        Ok(())
    }

    /// y = bf16(x * rsqrt(mean(x^2) + eps) * w), plain `w`.
    pub fn rmsnorm(&mut self, p: &Pass, m: usize, d: usize, eps: f32, x: View, w: View, y: View) -> Result<(), String> {
        let pso = self.pso("rmsnorm", self.s.norm, "rmsnorm")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, x, 0); set_view(p, w, 1); set_view(p, y, 2);
        set_u32(p, d as u32, 3); set_f32(p, eps, 4);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(1, m), size(1024, 1));
        Ok(())
    }

    /// Prefill GEMM on the tensor units: y[m,n] = x[m,:] . dequant(W[n,:]). Requires n % bn == 0, k % bk == 0 and the
    /// activation/output buffers to have rows padded to a multiple of `bm` (we round every scratch row count to 128).
    pub fn qgemm(&mut self, p: &Pass, cfg: QGemmCfg, wt: &QWeight, m: usize, x: View, y: View) -> Result<(), String> {
        let (bits, gs, n, k) = (wt.bits, wt.group_size, wt.n, wt.k);
        assert!(bits == 4 || bits == 6 || bits == 8);
        assert!(n % cfg.bn == 0 && k % cfg.bk == 0 && cfg.bk % 32 == 0 && gs as usize % 32 == 0);
        let extra = std::env::var("Q35_GEMM_DEFS").unwrap_or_default();
        let src = format!("{extra}\n#define BITS {bits}\n#define GS {gs}\n#define BM {}\n#define BN {}\n#define BK {}\n#define SG {}\n{}", cfg.bm, cfg.bn, cfg.bk, cfg.sg, self.s.qgemm);
        let pso = self.pso(&format!("qgemm_{bits}_{gs}_{}_{}_{}_{}", cfg.bm, cfg.bn, cfg.bk, cfg.sg), &src, "qgemm")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, x, 0); set_wview(p, wt, 1); set_view(p, wt.scales, 2); set_view(p, wt.biases, 3); set_view(p, y, 4);
        set_u32(p, m as u32, 5); set_u32(p, n as u32, 6); set_u32(p, k as u32, 7); set_u32(p, (wt.w.offset as u32 & 3) * 8, 8);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(n / cfg.bn, m.div_ceil(cfg.bm)), size(cfg.sg * 32, 1));
        Ok(())
    }

    /// Register-fragment NAX GEMM (`qmm_tgp`, MLX's `qmm_t_nax_tgp_impl` design): `bm` x `bn` tile, `bk` K step,
    /// `wm` x `wn` simdgroups. 4-bit g64.
    pub fn qmm_tgp(&mut self, p: &Pass, bm: usize, bn: usize, bk: usize, wm: usize, wn: usize, wt: &QWeight, m: usize, x: View, y: View) -> Result<(), String> {
        let (bits, gs, n, k) = (wt.bits, wt.group_size, wt.n, wt.k);
        assert!(bits == 4 && gs == 64 && n % bn == 0 && k % bk == 0 && bk % 32 == 0 && (bm / wm) % 16 == 0 && (bn / wn) % 32 == 0
                && (bn * bk / 16) % (wm * wn * 32) == 0, "qmm_tgp {bm}x{bn}x{bk} {wm}x{wn} n={n} k={k}");
        let extra = std::env::var("QT_DEFS").map(|v| v.replace(';', "\n") + "\n").unwrap_or_default();
        // 16-byte aligned weight rows -> one uint4 load per 32 codes (VJ is 16 or 32 -> whole uint4s only at 32)
        let v4 = wt.w.offset % 16 == 0 && (bn * bk / (wm * wn * 32)) >= 32 && std::env::var("QT_NO_V4").is_err();
        // software-pipelined weight path whenever each thread owns exactly one 32-value job (QT_NO_PF=1 off)
        let pf = (bn * bk == wm * wn * 32 * 32 || bn * bk == wm * wn * 32 * 16) && std::env::var("QT_NO_PF").is_err();
        let v4d = format!("{}{}", if v4 { "#define QT_V4 1\n" } else { "" }, if pf { "#define QT_PF 1\n" } else { "" });
        let src = format!("{extra}{v4d}#define BITS 4\n#define GS 64\n#define BM {bm}\n#define BN {bn}\n#define BK {bk}\n#define SG {}\n#define QT_BM {bm}\n#define QT_BN {bn}\n#define QT_BK {bk}\n#define QT_WM {wm}\n#define QT_WN {wn}\n{}", wm * wn, self.s.qgemm);
        let pso = self.pso(&format!("qmm_tgp_{bm}_{bn}_{bk}_{wm}_{wn}_{v4}_{pf}"), &src, "qmm_tgp")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, x, 0); set_wview(p, wt, 1); set_view(p, wt.scales, 2); set_view(p, wt.biases, 3); set_view(p, y, 4);
        set_u32(p, m as u32, 5); set_u32(p, n as u32, 6); set_u32(p, k as u32, 7); set_u32(p, (wt.w.offset as u32 & 3) * 8, 8);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(n / bn, m.div_ceil(bm)), size(wm * wn * 32, 1));
        Ok(())
    }

    /// DEV ONLY: run an MLX kernel compiled from a flattened source file (Q35_MLXQ_SRC, kernel Q35_MLXQ_FN, tile
    /// Q35_MLXQ_TILE=bm,bn,threads) to compare MLX's exact code in our harness.
    pub fn qmm_mlx_dev(&mut self, p: &Pass, wt: &QWeight, m: usize, x: View, y: View) -> Result<(), String> {
        let path = std::env::var("Q35_MLXQ_SRC").map_err(|_| "Q35_MLXQ_SRC")?;
        let fname = std::env::var("Q35_MLXQ_FN").unwrap_or("mlx_qmm_stg".into());
        let t: Vec<usize> = std::env::var("Q35_MLXQ_TILE").unwrap_or("64,64,128".into()).split(',').filter_map(|v| v.parse().ok()).collect();
        let src = std::fs::read_to_string(&path).map_err(|e| e.to_string())?;
        if std::env::var("DBG").is_ok() { eprintln!("  w offset {} (mod 4 = {}, mod 16 = {})", wt.w.offset, wt.w.offset % 4, wt.w.offset % 16); }
        let pso = self.pso(&format!("mlxdev_{fname}"), &src, &fname)?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, wt.w, 0); set_view(p, wt.scales, 1); set_view(p, wt.biases, 2); set_view(p, x, 3); set_view(p, y, 4);
        set_u32(p, wt.k as u32, 5); set_u32(p, wt.n as u32, 6); set_u32(p, m as u32, 7); set_u32(p, 0, 8);
        for i in 9..16 { set_view(p, wt.scales, i); }
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(wt.n / t[1], m.div_ceil(t[0])), size(t[2], 1));
        Ok(())
    }

    /// MLX `qmm_t_nax_staged_impl` port for prefill (`qmm_stg`, qgemm.metal): 64x64x64 tile, 4 simdgroups.
    pub fn qmm_stg(&mut self, p: &Pass, wt: &QWeight, m: usize, x: View, y: View) -> Result<(), String> {
        let (n, k) = (wt.n, wt.k);
        assert!(wt.bits == 4 && wt.group_size == 64 && n % 64 == 0 && k % 64 == 0, "qmm_stg n={n} k={k}");
        let v4 = wt.w.offset % 16 == 0;
        let src = format!("{}#define BITS 4\n#define GS 64\n#define BM 64\n#define BN 64\n#define BK 64\n#define SG 4\n#define QT_BM 64\n#define QT_BN 64\n#define QT_BK 64\n#define QT_WM 2\n#define QT_WN 2\n{}",
                          if v4 { "#define QT_V4 1\n" } else { "" }, self.s.qgemm);
        let pso = self.pso(&format!("qmm_stg_{v4}"), &src, "qmm_stg")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, x, 0); set_wview(p, wt, 1); set_view(p, wt.scales, 2); set_view(p, wt.biases, 3); set_view(p, y, 4);
        set_u32(p, m as u32, 5); set_u32(p, n as u32, 6); set_u32(p, k as u32, 7); set_u32(p, (wt.w.offset as u32 & 3) * 8, 8);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(n / 64, m.div_ceil(64)), size(128, 1));
        Ok(())
    }

    /// Staged NAX GEMM for short batches (the speculative verify pass, 2..31 rows): MLX's `qmm_t_nax_staged_impl`
    /// design — weights dequantized ONCE into a double-buffered threadgroup tile, activations in registers,
    /// tensor-unit MMA — so the SIMT lanes do not pay m FMAs per weight. 4-bit g64 only (one scale fetch per
    /// staging chunk); `bm` rows x `bn` cols per threadgroup of `bm/16` simdgroups, `bk` = K step (must be 64).
    pub fn qverify(&mut self, p: &Pass, bm: usize, bn: usize, bk: usize, splits: usize, wt: &QWeight, m: usize, x: View, y: View) -> Result<(), String> {
        let (bits, gs, n, k) = (wt.bits, wt.group_size, wt.n, wt.k);
        let nsg = bm / 16;
        let nread = bk / 2 * bn / (nsg * 32);
        assert!(bits == 4 && gs == 64 && bk == 64 && bn % 32 == 0 && n % bn == 0 && k % (bk * splits) == 0
                && bm % 16 == 0 && nread % 4 == 0 && nread * 2 <= gs as usize
                && bn * (bk + 8) * 2 * 2 <= 32768      // both staged tiles must fit threadgroup memory
                && (splits == 1 || (splits <= QPART_SPLITS && m <= QPART_ROWS)),
                "qverify tile {bm}x{bn}x{bk}x{splits} does not fit bits={bits} gs={gs} n={n} k={k} m={m}");
        let split = if splits > 1 { format!("#define QVSPLIT {splits}\n") } else { String::new() };
        let extra = match std::env::var("QV_DEFS") { Ok(v) if !v.is_empty() => format!("{v}\n"), _ => String::new() };
        let src = format!("{extra}{split}#define BITS {bits}\n#define GS {gs}\n#define BM {bm}\n#define BN {bn}\n#define BK {bk}\n{}", self.s.qverify);
        let pso = self.pso(&format!("qverify_{bits}_{gs}_{bm}_{bn}_{bk}_{splits}"), &src, "qverify")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, x, 0); set_wview(p, wt, 1); set_view(p, wt.scales, 2); set_view(p, wt.biases, 3); set_view(p, y, 4);
        set_u32(p, m as u32, 5); set_u32(p, n as u32, 6); set_u32(p, k as u32, 7); set_u32(p, (wt.w.offset as u32 & 3) * 8, 8);
        if splits > 1 {
            if self.qpart.is_none() { self.qpart = Some(self.dev.alloc(QPART_SPLITS * QPART_ROWS * VOCAB * 4)?); }
            set_view(p, View::new(self.qpart.as_ref().unwrap()), 9);
        }
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(MTLSize { width: n / bn, height: m.div_ceil(bm), depth: splits }, size(nsg * 32, 1));
        if splits > 1 {
            let pso = self.pso("qverify_combine", &src, "qverify_combine")?;
            p.enc.setComputePipelineState(&pso);
            set_view(p, View::new(self.qpart.as_ref().unwrap()), 0); set_view(p, y, 1);
            set_u32(p, m as u32, 2); set_u32(p, n as u32, 3); set_u32(p, splits as u32, 4);
            p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(m * n, 1), size(256, 1));
        }
        Ok(())
    }

    /// Direct-register NAX verify GEMM (`qvdirect` in qverify.metal): `bn` columns per simdgroup, `nsg` simdgroups split K
    /// inside a threadgroup, `splits` grid-z K splits (fp32 partials + `qverify_combine`). 4-bit g64, K % 256 == 0, m <= 16.
    pub fn qvdirect(&mut self, p: &Pass, bn: usize, nsg: usize, splits: usize, wt: &QWeight, m: usize, x: View, y: View) -> Result<(), String> {
        let (bits, gs, n, k) = (wt.bits, wt.group_size, wt.n, wt.k);
        assert!(bits == 4 && gs == 64 && k % 256 == 0 && bn % 32 == 0 && n % bn == 0 && (1..=16).contains(&m)
                && (k / 256) >= nsg * splits && (splits == 1 || (splits <= QPART_SPLITS && m <= QPART_ROWS)),
                "qvdirect {bn}x{nsg}x{splits} does not fit bits={bits} gs={gs} n={n} k={k} m={m}");
        let split = if splits > 1 { format!("#define QVSPLIT {splits}\n") } else { String::new() };
        let extra = match std::env::var("QV_DEFS") { Ok(v) if !v.is_empty() => format!("{v}\n"), _ => String::new() };
        let src = format!("{extra}{split}#define BITS 4\n#define GS 64\n#define BM 64\n#define BN 64\n#define BK 64\n#define QD_BN {bn}\n#define QD_NSG {nsg}\n{}", self.s.qverify);
        let pso = self.pso(&format!("qvdirect_{bn}_{nsg}_{splits}"), &src, "qvdirect")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, x, 0); set_wview(p, wt, 1); set_view(p, wt.scales, 2); set_view(p, wt.biases, 3); set_view(p, y, 4);
        set_u32(p, m as u32, 5); set_u32(p, n as u32, 6); set_u32(p, k as u32, 7); set_u32(p, (wt.w.offset as u32 & 3) * 8, 8);
        if splits > 1 {
            if self.qpart.is_none() { self.qpart = Some(self.dev.alloc(QPART_SPLITS * QPART_ROWS * VOCAB * 4)?); }
            set_view(p, View::new(self.qpart.as_ref().unwrap()), 9);
        }
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(MTLSize { width: n / bn, height: 1, depth: splits }, size(nsg * 32, 1));
        if splits > 1 {
            let pso = self.pso("qverify_combine", &src, "qverify_combine")?;
            p.enc.setComputePipelineState(&pso);
            set_view(p, View::new(self.qpart.as_ref().unwrap()), 0); set_view(p, y, 1);
            set_u32(p, m as u32, 2); set_u32(p, n as u32, 3); set_u32(p, splits as u32, 4);
            p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(m * n, 1), size(256, 1));
        }
        Ok(())
    }

    /// Native-int4 NAX verify GEMM (`qvnax`, oMLX's small-row design): (k splits, partitions) by oMLX's geometry rule
    /// unless forced. 4-bit g64, K % 256 == 0, N % 128 == 0, m <= 8. `packed` = `wt` is in the tile layout.
    pub fn qvnax(&mut self, p: &Pass, force: Option<(usize, usize)>, packed: bool, wt: &QWeight, m: usize, x: View, y: View) -> Result<(), String> {
        self.qvnax_seg(p, force, packed, wt, &[wt.n], false, m, x, &[y])
    }

    /// `qvnax` over concatenated same-input projections: `segs` = each member's N (sum = wt.n), `ys` = their outputs.
    /// `swiglu`: two equal segments (gate, up) -> ys[0] = swiglu(gate, up) [m, N/2] (forces a K split: the combine
    /// pass does the epilogue).
    pub fn qvnax_seg(&mut self, p: &Pass, force: Option<(usize, usize)>, packed: bool, wt: &QWeight, segs: &[usize], swiglu: bool,
                     m: usize, x: View, ys: &[View]) -> Result<(), String> {
        let (bits, gs, n, k) = (wt.bits, wt.group_size, wt.n, wt.k);
        const TILE: usize = 128;
        assert!(bits == 4 && gs == 64 && k % 256 == 0 && n % TILE == 0 && (1..=8).contains(&m), "qvnax: n={n} k={k} m={m}");
        assert!(!segs.is_empty() && segs.len() <= 3 && segs.len() == ys.len() && segs.iter().sum::<usize>() == n && segs.iter().all(|s| s % TILE == 0));
        assert!(!swiglu || (segs.len() == 2 && segs[0] == segs[1]));
        let (steps, tiles) = (k / 256, n / TILE);
        let (ksplit, parts) = force.unwrap_or_else(|| {
            let lo = if swiglu { 2 } else { 1 };
            let ks = (lo..=steps).filter(|d| steps % d == 0 && tiles * d <= 1400).max()
                .or_else(|| (lo..=steps).find(|d| steps % d == 0)).unwrap_or(1);
            (ks, if tiles < 256 && (steps / ks) % 2 == 0 { 2 } else { 1 })
        });
        assert!(steps % ksplit == 0 && (steps / ksplit) % parts == 0 && ksplit * m * n <= QN_PART_ELEMS && (!swiglu || ksplit > 1), "qvnax geometry {ksplit}x{parts}");
        let mut defs = String::new();
        if ksplit > 1 { defs += &format!("#define QVSPLIT {ksplit}\n"); }
        if packed { defs += "#define QN_PACKED 1\n"; }
        if segs.len() >= 2 { defs += &format!("#define QN_N1 {}\n", segs[0]); }
        if segs.len() == 3 { defs += &format!("#define QN_N2 {}\n", segs[0] + segs[1]); }
        if swiglu { defs += "#define QN_SWIGLU 1\n"; }
        let src = format!("{defs}#define BITS 4\n#define GS 64\n#define BM 64\n#define BN 64\n#define BK 64\n#define QN_TILE {TILE}\n#define QN_SG {}\n#define QN_PARTS {parts}\n#define QN_K {k}\n#define QN_N {n}\n{}", TILE / 16, self.s.qverify);
        let key = format!("qvnax_{n}_{k}_{ksplit}_{parts}_{packed}_{segs:?}_{swiglu}");
        let pso = self.pso(&key, &src, "qvnax")?;
        let y1 = *ys.get(1).unwrap_or(&ys[0]); let y2 = *ys.get(2).unwrap_or(&ys[0]);
        p.enc.setComputePipelineState(&pso);
        set_view(p, x, 0); set_wview(p, wt, 1); set_view(p, wt.scales, 2); set_view(p, wt.biases, 3); set_view(p, ys[0], 4);
        set_u32(p, m as u32, 5); set_u32(p, (wt.w.offset as u32 & 3) * 8, 8);
        set_view(p, y1, 10); set_view(p, y2, 11);
        if ksplit > 1 {
            if self.qnpart.is_none() { self.qnpart = Some(self.dev.alloc(QN_PART_ELEMS * 4)?); }
            set_view(p, View::new(self.qnpart.as_ref().unwrap()), 9);
        }
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(MTLSize { width: tiles, height: ksplit, depth: 1 }, size(TILE / 16 * parts * 32, 1));
        if ksplit > 1 {
            let pso = self.pso(&format!("{key}_combine"), &src, "qvnax_combine")?;
            p.enc.setComputePipelineState(&pso);
            set_view(p, View::new(self.qnpart.as_ref().unwrap()), 0); set_view(p, ys[0], 1); set_view(p, y1, 2); set_view(p, y2, 3);
            set_u32(p, m as u32, 4); set_u32(p, ksplit as u32, 5);
            let outs = if swiglu { m * segs[0] } else { m * n };
            p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(outs, 1), size(256, 1));
        }
        Ok(())
    }

    /// Whether `qvnax` can serve this weight (4-bit g64, N % 128 == 0, K % 256 == 0).
    pub fn qvnax_fits(w: &QWeight) -> bool { w.bits == 4 && w.group_size == 64 && w.n % 128 == 0 && w.k % 256 == 0 }

    /// Build tile-repacked copies (GPU repack, arenas of <= 4 GB) for the 2..8-row verify kernel. Each group is a set of
    /// same-input projections packed back to back along N (the tile-major layout makes that a plain concatenation), so
    /// one dispatch serves them all. The stock copies stay (decode matvec and prefill GEMM read them). Returns the new
    /// arenas (for residency).
    pub fn pack_verify(&mut self, groups: &[Vec<QWeight>]) -> Result<Vec<Buffer>, String> {
        const ARENA: usize = 4 << 30;
        let key = |g: &[QWeight]| g.iter().map(|w| (metal_rt::gpu_address(w.w.buf), w.w.offset)).collect::<Vec<_>>();
        let mut plan: Vec<(Vec<QWeight>, usize, usize, usize, usize)> = Vec::new();   // group, arena, codes, scales, biases
        let (mut arena, mut off, mut sizes) = (self.packed_bufs.len(), 0usize, Vec::new());
        for g in groups {
            if g.is_empty() || !g.iter().all(|w| Self::qvnax_fits(w) && w.k == g[0].k) || self.packed.contains_key(&key(g))
                || plan.iter().any(|(p, ..)| key(p) == key(g)) { continue; }
            let cb: usize = g.iter().map(|w| w.n * w.k / 2).sum();
            let ab: usize = g.iter().map(|w| w.n * (w.k / 64) * 2).sum();
            let need = cb + 2 * ab;
            if off + need > ARENA { sizes.push(off); arena += 1; off = 0; }
            plan.push((g.clone(), arena, off, off + cb, off + cb + ab));
            off += need;
        }
        if plan.is_empty() { return Ok(Vec::new()); }
        sizes.push(off);
        let first = self.packed_bufs.len();
        for sz in &sizes { self.packed_bufs.push(self.dev.alloc(*sz)?); }
        let src = format!("#define BITS 4\n#define GS 64\n#define BM 64\n#define BN 64\n#define BK 64\n{}", self.s.qverify);
        let pc = self.pso("qvnax_pack_codes", &src, "qvnax_pack_codes")?;
        let pa = self.pso("qvnax_pack_affine", &src, "qvnax_pack_affine")?;
        let p = self.begin()?;
        for (g, a, co, so, bo) in &plan {
            let dst = &self.packed_bufs[*a];
            let (mut c, mut sa) = (*co, 0usize);
            for w in g {
                let gr = w.k / 64;
                p.enc.setComputePipelineState(&pc);
                set_wview(&p, w, 0); set_view(&p, View { buf: dst, offset: c }, 1);
                set_u32(&p, w.n as u32, 2); set_u32(&p, w.k as u32, 3); set_u32(&p, (w.w.offset as u32 & 3) * 8, 4);
                p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(w.n * w.k / 8, 1), size(256, 1));
                for (src, o) in [(w.scales, *so + sa), (w.biases, *bo + sa)] {
                    p.enc.setComputePipelineState(&pa);
                    set_view(&p, src, 0); set_view(&p, View { buf: dst, offset: o }, 1);
                    set_u32(&p, w.n as u32, 2); set_u32(&p, gr as u32, 3);
                    p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(w.n * gr, 1), size(256, 1));
                }
                c += w.n * w.k / 2; sa += w.n * gr * 2;
            }
        }
        p.finish()?;
        for (g, a, co, so, bo) in plan { self.packed.insert(key(&g), (a, co, so, bo)); }
        Ok(self.packed_bufs[first..].to_vec())
    }

    /// The tile-repacked copy of the projection group `ws` (`pack_verify`), as an owned buffer handle + offsets.
    pub fn packed_of(&self, ws: &[QWeight]) -> Option<(Buffer, usize, usize, usize)> {
        let key: Vec<(u64, usize)> = ws.iter().map(|w| (metal_rt::gpu_address(w.w.buf), w.w.offset)).collect();
        self.packed.get(&key).map(|&(a, c, s, b)| (self.packed_bufs[a].clone(), c, s, b))
    }

    /// Run the projection group `ws` (same input) through its packed copy: ys[i] = x . ws[i]; `swiglu` (ws = [gate, up])
    /// writes ys[0] = swiglu(gate, up). Returns false (nothing encoded) if the group has no packed copy.
    pub fn qvnax_group(&mut self, p: &Pass, ws: &[QWeight], swiglu: bool, m: usize, x: View, ys: &[View]) -> Result<bool, String> {
        let Some((buf, co, so, bo)) = self.packed_of(ws) else { return Ok(false) };
        let n: usize = ws.iter().map(|w| w.n).sum();
        let pw = QWeight { w: View { buf: &buf, offset: co }, scales: View { buf: &buf, offset: so }, biases: View { buf: &buf, offset: bo }, n, ..ws[0] };
        let segs: Vec<usize> = ws.iter().map(|w| w.n).collect();
        self.qvnax_seg(p, None, true, &pw, &segs, swiglu, m, x, ys)?;
        Ok(true)
    }

    /// Native-int4 NAX prefill GEMM (`qnax_gemm`) on a tile-repacked weight `pw` (see `pack_verify`): `bm` rows per
    /// threadgroup of `sg` simdgroups. `xsum` scratch: [m][k/64] fp32 (allocated here, grown on demand).
    pub fn qnax_gemm(&mut self, p: &Pass, bm: usize, sg: usize, pw: &QWeight, m: usize, x: View, y: View) -> Result<(), String> {
        let (n, k) = (pw.n, pw.k);
        assert!(pw.bits == 4 && pw.group_size == 64 && n % 128 == 0 && k % 128 == 0 && m >= 1);
        let need = m * (k / 64) * 4;
        if self.xsum.as_ref().map_or(true, |b| metal_rt::buffer_len(b) < need) { self.xsum = Some(self.dev.alloc(need.max(1 << 20))?); }
        let xs = self.xsum.clone().unwrap();
        let src = format!("#define BITS 4\n#define GS 64\n#define BM 64\n#define BN 64\n#define BK 64\n#define QN_TILE 128\n#define QN_SG 8\n#define QN_PARTS 1\n#define QN_K {k}\n#define QN_N {n}\n#define QG_BM {bm}\n#define QG_SG {sg}\n{}", self.s.qverify);
        let ps = self.pso(&format!("qnax_xsum_{n}_{k}_{bm}_{sg}"), &src, "qnax_xsum")?;
        p.enc.setComputePipelineState(&ps);
        set_view(p, x, 0); set_view(p, View::new(&xs), 1); set_u32(p, m as u32, 2); set_u32(p, k as u32, 3);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size((k / 64).div_ceil(8), m), size(256, 1));
        let pg = self.pso(&format!("qnax_gemm_{n}_{k}_{bm}_{sg}"), &src, "qnax_gemm")?;
        p.enc.setComputePipelineState(&pg);
        set_view(p, x, 0); set_wview(p, pw, 1); set_view(p, pw.scales, 2); set_view(p, pw.biases, 3); set_view(p, y, 4);
        set_u32(p, m as u32, 5); set_view(p, View::new(&xs), 6);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(n / 128, m.div_ceil(bm)), size(sg * 32, 1));
        Ok(())
    }

    /// Repack a 4-bit g64 weight into `qvnax`'s tile layout (oMLX qwen35_packed_linear): codes [tile][group][col][32 B],
    /// scales/biases [tile][group/4][col][4]. Returns (codes, scales, biases) buffers.
    pub fn qvnax_pack(&self, wt: &QWeight) -> Result<(Buffer, Buffer, Buffer), String> {
        const TILE: usize = 128;
        let (n, k) = (wt.n, wt.k);
        assert!(wt.bits == 4 && wt.group_size == 64 && n % TILE == 0 && k % 256 == 0);
        let groups = k / 64;
        let rb = k / 2;
        let src = unsafe { std::slice::from_raw_parts((metal_rt::contents_ptr(wt.w.buf) as *const u8).add(wt.w.offset), n * rb) };
        let sc = unsafe { std::slice::from_raw_parts((metal_rt::contents_ptr(wt.scales.buf) as *const u8).add(wt.scales.offset) as *const u16, n * groups) };
        let bi = unsafe { std::slice::from_raw_parts((metal_rt::contents_ptr(wt.biases.buf) as *const u8).add(wt.biases.offset) as *const u16, n * groups) };
        let wb = self.dev.alloc(n * rb)?; let sb = self.dev.alloc(n * groups * 2)?; let bb = self.dev.alloc(n * groups * 2)?;
        let wd = unsafe { std::slice::from_raw_parts_mut(metal_rt::contents_ptr(&wb) as *mut u8, n * rb) };
        let sd = unsafe { std::slice::from_raw_parts_mut(metal_rt::contents_ptr(&sb) as *mut u16, n * groups) };
        let bd = unsafe { std::slice::from_raw_parts_mut(metal_rt::contents_ptr(&bb) as *mut u16, n * groups) };
        for t in 0..n / TILE { for g in 0..groups { for c in 0..TILE {
            let col = t * TILE + c;
            let dst = ((t * groups + g) * TILE + c) * 32;
            wd[dst..dst + 32].copy_from_slice(&src[col * rb + g * 32..col * rb + g * 32 + 32]);
            let a = ((t * (groups / 4) + g / 4) * TILE + c) * 4 + g % 4;
            sd[a] = sc[col * groups + g]; bd[a] = bi[col * groups + g];
        } } }
        Ok((wb, sb, bb))
    }

    /// Debug probe for the 16x32x16 NAX register layout: dumps every cooperative-tensor register's coordinate
    /// and a product computed with the assumed convention into `out` (see `qverify-probe`).
    pub fn qverify_probe(&mut self, p: &Pass, out: View) -> Result<(), String> {
        let extra = std::env::var("QVP_DEFS").map(|v| v.replace(';', "\n") + "\n").unwrap_or_default();
        let src = format!("{extra}#define PROBE 1\n#define BITS 4\n#define GS 64\n#define BM 64\n#define BN 64\n#define BK 64\n{}", self.s.qverify);
        let pso = self.pso(&format!("qverify_probe{extra}"), &src, "qvprobe")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, out, 0);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(1, 1), size(32, 1));
        Ok(())
    }

    /// a = bf16(a + b) then y = rmsnorm(a, w) — one pass, one dispatch.
    pub fn rmsnorm_add(&mut self, p: &Pass, m: usize, d: usize, eps: f32, a: View, b: View, w: View, y: View) -> Result<(), String> {
        let pso = self.pso("rmsnorm_add", self.s.norm, "rmsnorm_add")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, a, 0); set_view(p, b, 1); set_view(p, w, 2); set_view(p, y, 3);
        set_u32(p, d as u32, 4); set_f32(p, eps, 5);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(1, m), size(1024, 1));
        Ok(())
    }

    /// a += b (bf16 rounding), in place.
    pub fn add_bf16(&mut self, p: &Pass, n: usize, a: View, b: View) -> Result<(), String> {
        let pso = self.pso("add_bf16", self.s.norm, "add_bf16")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, a, 0); set_view(p, b, 1); set_u32(p, n as u32, 2);
        p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(n, 1), size(256, 1));
        Ok(())
    }

    /// Quantized embedding gather: out[t, :] = dequant(W[ids[t], :]).
    pub fn embed(&mut self, p: &Pass, t: usize, h: usize, wt: &QWeight, ids: View, out: View) -> Result<(), String> {
        assert!(wt.bits == 4);
        let pso = self.pso("embed_q4", self.s.misc, "embed_q4")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, ids, 0); set_wview(p, wt, 1); set_view(p, wt.scales, 2); set_view(p, wt.biases, 3); set_view(p, out, 4);
        set_u32(p, h as u32, 5); set_u32(p, wt.group_size, 6); set_u32(p, (wt.w.offset as u32 & 3) * 8, 7);
        p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(h / 8, t), size(128, 1));
        Ok(())
    }

    pub fn swiglu(&mut self, p: &Pass, n: usize, gate: View, up: View, out: View) -> Result<(), String> {
        let pso = self.pso("swiglu", self.s.mlp, "swiglu")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, gate, 0); set_view(p, up, 1); set_view(p, out, 2); set_u32(p, n as u32, 3);
        p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(n, 1), size(256, 1));
        Ok(())
    }

    /// Two matvecs that share the input row: y1 = x . W1, y2 = x . W2 in one dispatch (W1/W2 must have the same shape).
    pub fn qmv2(&mut self, p: &Pass, w1: &QWeight, w2: &QWeight, m: usize, x: View, y1: View, y2: View) -> Result<(), String> {
        assert!(w1.n == w2.n && w1.k == w2.k && w1.bits == w2.bits && w1.group_size == w2.group_size);
        let cfg = default_qmv_cfg(w1.n, w1.k);
        let (bits, gs, n, k) = (w1.bits, w1.group_size, w1.n, w1.k);
        let src = format!("#define BITS {bits}\n#define GS {gs}\n#define RT {}\n#define NSG {}\n{}", cfg.rt, cfg.nsg, self.s.qmv);
        let pso = self.pso(&format!("qmv2_{bits}_{gs}_{}_{}", cfg.rt, cfg.nsg), &src, "qmv2")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, x, 0);
        set_wview(p, w1, 1); set_view(p, w1.scales, 2); set_view(p, w1.biases, 3);
        set_wview(p, w2, 4); set_view(p, w2.scales, 5); set_view(p, w2.biases, 6);
        set_view(p, y1, 7); set_view(p, y2, 8);
        set_u32(p, n as u32, 9); set_u32(p, k as u32, 10);
        set_u32(p, (w1.w.offset as u32 & 3) * 8, 11); set_u32(p, (w2.w.offset as u32 & 3) * 8, 12);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(n.div_ceil(cfg.rt), m), size(cfg.nsg * 32, 1));
        Ok(())
    }

    /// Multi-row (2..=8) fused gate+up+SwiGLU for the speculative verify pass: activations loaded once for both matrices,
    /// no separate swiglu dispatch. Bit-identical to gate/up `qmv_mt` + `swiglu` at the same `nsg`.
    /// `Q35_GUMT=rt,nsg` overrides the geometry (sweeps).
    pub fn qmv_gate_up_mt(&mut self, p: &Pass, gate: &QWeight, up: &QWeight, m: usize, x: View, y: View) -> Result<(), String> {
        assert!(gate.n == up.n && gate.k == up.k && gate.bits == up.bits && gate.group_size == up.group_size && (2..=8).contains(&m));
        let (bits, gs, n, k) = (gate.bits, gate.group_size, gate.n, gate.k);
        // swept at 2-6 rows (Q35_GUMT): rt=2 / nsg=4 everywhere (rt=4 costs ~10 % here: twice the accumulators)
        let mut cfg = QmvCfg { rt: 2, nsg: if k >= 2048 { 4 } else { 1 } };
        if let Some(v) = std::env::var("Q35_GUMT").ok() {
            let a: Vec<usize> = v.split(',').filter_map(|s| s.trim().parse().ok()).collect();
            if a.len() == 2 { cfg = QmvCfg { rt: a[0], nsg: a[1] }; }
        }
        assert!(cfg.rt * m <= 32);
        let src = format!("#define BITS {bits}\n#define GS {gs}\n#define RT {}\n#define NSG {}\n#define MT {m}\n{}", cfg.rt, cfg.nsg, self.s.qmv);
        let pso = self.pso(&format!("qmv_gate_up_mt_{bits}_{gs}_{}_{}_{m}", cfg.rt, cfg.nsg), &src, "qmv_gate_up_mt")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, x, 0);
        set_wview(p, gate, 1); set_view(p, gate.scales, 2); set_view(p, gate.biases, 3);
        set_wview(p, up, 4); set_view(p, up.scales, 5); set_view(p, up.biases, 6);
        set_view(p, y, 7); set_u32(p, n as u32, 8); set_u32(p, k as u32, 9);
        set_u32(p, (gate.w.offset as u32 & 3) * 8, 10); set_u32(p, (up.w.offset as u32 & 3) * 8, 11);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(n.div_ceil(cfg.rt), 1), size(cfg.nsg * 32, 1));
        Ok(())
    }

    /// y[m, n] = swiglu(x[m,:] . dequant(gate[n,:]), x[m,:] . dequant(up[n,:])) — one dispatch instead of three.
    pub fn qmv_gate_up(&mut self, p: &Pass, gate: &QWeight, up: &QWeight, m: usize, x: View, y: View) -> Result<(), String> {
        assert!(gate.n == up.n && gate.k == up.k);
        let (bits, gs, n, k) = (gate.bits, gate.group_size, gate.n, gate.k);
        let nsg = if k >= 2048 { 2 } else { 1 };
        let src = format!("#define BITS {bits}\n#define GS {gs}\n#define BITS2 {}\n#define GS2 {}\n#define NSG {nsg}\n#define GATHER 0\n#define RT 1\n#define GRT 1\n{}",
                           up.bits, up.group_size, self.s.qmv);
        let pso = self.pso(&format!("qmv_gate_up_{}_{}_{}_{}_{nsg}", bits, gs, up.bits, up.group_size), &src, "qmv_gate_up")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, x, 0);
        set_wview(p, gate, 1); set_view(p, gate.scales, 2); set_view(p, gate.biases, 3);
        set_wview(p, up, 4); set_view(p, up.scales, 5); set_view(p, up.biases, 6);
        set_view(p, y, 7); set_u32(p, n as u32, 8); set_u32(p, k as u32, 9);
        set_view(p, x, 10); set_u32(p, 1, 11);                       // inds (unused), xdiv
        set_u32(p, (gate.w.offset as u32 & 3) * 8, 12); set_u32(p, (up.w.offset as u32 & 3) * 8, 13);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(n, m), size(nsg * 32, 1));
        Ok(())
    }

    pub fn argmax_bf16(&mut self, p: &Pass, n: usize, x: View, out: View) -> Result<(), String> {
        let pso = self.pso("argmax_bf16", self.s.misc, "argmax_bf16")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, x, 0); set_view(p, out, 1); set_u32(p, n as u32, 2);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(1, 1), size(1024, 1));
        Ok(())
    }

    // ---- full attention ----
    #[allow(clippy::too_many_arguments)]
    pub fn attn_prep(&mut self, p: &Pass, t: usize, cap: usize, pos0: usize, log_theta: f32, eps: f32,
                     qproj: View, kproj: View, vproj: View, qw: View, kw: View, qout: View, kc: View, vc: View) -> Result<(), String> {
        let pso = self.pso("attn_prep", self.s.attn, "attn_prep")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, qproj, 0); set_view(p, kproj, 1); set_view(p, vproj, 2); set_view(p, qw, 3); set_view(p, kw, 4);
        set_view(p, qout, 5); set_view(p, kc, 6); set_view(p, vc, 7);
        set_u32(p, cap as u32, 8); set_u32(p, pos0 as u32, 9); set_f32(p, log_theta, 10); set_f32(p, eps, 11); set_u32(p, t as u32, 12);
        if let Some((rt, rm)) = self.rope.as_ref().or(self.null_rope.as_ref()) { set_view(p, View::new(rt), 20); set_view(p, View::new(rm), 21); } p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(24 + 2 * 4, t), size(32, 1));
        Ok(())
    }

    pub fn attn_simple(&mut self, p: &Pass, t: usize, cap: usize, pos0: usize, scale: f32, q: View, kc: View, vc: View, out: View) -> Result<(), String> {
        let pso = self.pso("attn_simple", self.s.attn, "attn_simple")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, q, 0); set_view(p, kc, 1); set_view(p, vc, 2); set_view(p, out, 3);
        set_u32(p, cap as u32, 4); set_u32(p, pos0 as u32, 5); set_f32(p, scale, 6); set_u32(p, t as u32, 7);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(24, t), size(32, 1));
        Ok(())
    }

    /// Tensor-unit causal flash attention for prefill batches (one threadgroup per 64 query rows and q head).
    pub fn attn_flash(&mut self, p: &Pass, t: usize, cap: usize, pos0: usize, scale: f32, q: View, kc: View, vc: View, out: View) -> Result<(), String> {
        // register-resident kernel (`attn_fa`, MLX steel-attention NAX style) unless Q35_FLASH_V1=1 / Q35_FLASH is set
        if std::env::var("Q35_FLASH_V1").is_err() && std::env::var("Q35_FLASH").is_err() {
            let defs = std::env::var("Q35_FA_DEFS").map(|v| v.replace(';', "\n") + "\n").unwrap_or_default();
            let fname = match std::env::var("Q35_FA").as_deref() { Ok("4") => "attn_fa4", Ok("1") => "attn_fa1", _ => "attn_fa" };
            let nthr = if fname == "attn_fa1" { 128 } else { 256 };
            let pso = self.pso(&format!("{fname}{defs}"), &format!("{defs}#define SG 8\n{}", self.s.flash), fname)?;
            p.enc.setComputePipelineState(&pso);
            set_view(p, q, 0); set_view(p, kc, 1); set_view(p, vc, 2); set_view(p, out, 3);
            set_u32(p, t as u32, 4); set_u32(p, cap as u32, 5); set_u32(p, pos0 as u32, 6); set_f32(p, scale, 7);
            p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(t.div_ceil(64), 24), size(nthr, 1));
            return Ok(());
        }
        // Q35_FLASH=bq,bkv,sg overrides the tile (sweeping this is how the default was picked)
        let (bq, bkv, sg) = std::env::var("Q35_FLASH").ok().and_then(|v| {
            let n: Vec<usize> = v.split(',').filter_map(|x| x.trim().parse().ok()).collect();
            (n.len() == 3).then(|| (n[0], n[1], n[2]))
        }).unwrap_or((64, 64, 8));   // swept on a 32k prompt; BQ must stay 64 (smaller query tiles are not correct:
                                     // the matmul2d destination layout is only valid for the full 64-row tile)
        let defs = std::env::var("Q35_FLASH_DEFS").unwrap_or_default();   // bisecting: FLASH_NO_S / FLASH_NO_SM / FLASH_NO_O
        let src = format!("{defs}\n#define SG {sg}\n#define BQ {bq}\n#define BKV {bkv}\n{}", self.s.flash);
        let pso = self.pso(&format!("attn_flash_{bq}_{bkv}_{sg}_{defs}"), &src, "attn_flash")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, q, 0); set_view(p, kc, 1); set_view(p, vc, 2); set_view(p, out, 3);
        set_u32(p, t as u32, 4); set_u32(p, cap as u32, 5); set_u32(p, pos0 as u32, 6); set_f32(p, scale, 7);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(t.div_ceil(64), 24), size(sg * 32, 1));
        Ok(())
    }

    /// Split-K decode attention: `part` is [NKV][nchunks][NGT][HD+2] fp32 scratch for one query row.
    /// `qs` = rows per q head (1 for a decode row, `t` when one row of a verify batch is picked out of the head-major q).
    #[allow(clippy::too_many_arguments)]
    pub fn attn_decode(&mut self, p: &Pass, l: usize, cap: usize, scale: f32, q: View, qs: usize, kc: View, vc: View, part: View, out: View) -> Result<(), String> {
        let nchunks = l.div_ceil(128).max(1);
        let pso = self.pso("attn_decode_partial", self.s.attn, "attn_decode_partial")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, q, 0); set_view(p, kc, 1); set_view(p, vc, 2); set_view(p, part, 3);
        set_u32(p, cap as u32, 4); set_u32(p, l as u32, 5); set_f32(p, scale, 6); set_u32(p, nchunks as u32, 7); set_u32(p, qs as u32, 8);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(nchunks, NKV), size(256, 1));
        let pso = self.pso("attn_decode_combine", self.s.attn, "attn_decode_combine")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, part, 0); set_view(p, out, 1); set_u32(p, nchunks as u32, 2);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(NQ, 1), size(256, 1));
        Ok(())
    }

    /// Multi-row split-K decode attention (the speculative verify): all `rows` query rows in ONE dispatch pair,
    /// every K/V line read once and shared by all rows (simdgroup r computes row r). `pos0` = position of row 0;
    /// row r attends 0 .. pos0+r. `qs` = rows per head in the head-major q. `part` must hold
    /// `nchunks * NKV * rows * (NQ/NKV) * (HD+2)` fp32.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_decode_rows(&mut self, p: &Pass, pos0: usize, rows: usize, cap: usize, scale: f32, q: View, qs: usize, kc: View, vc: View, part: View, out: View) -> Result<(), String> {
        let nchunks = (pos0 + rows).div_ceil(128).max(1);
        let pso = self.pso("attn_rows_partial", self.s.attn, "attn_rows_partial")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, q, 0); set_view(p, kc, 1); set_view(p, vc, 2); set_view(p, part, 3);
        set_u32(p, cap as u32, 4); set_u32(p, pos0 as u32, 5); set_f32(p, scale, 6); set_u32(p, nchunks as u32, 7);
        set_u32(p, rows as u32, 8); set_u32(p, qs as u32, 9);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(nchunks, NKV), size(rows * 32, 1));
        let pso = self.pso("attn_rows_combine", self.s.attn, "attn_rows_combine")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, part, 0); set_view(p, out, 1); set_u32(p, nchunks as u32, 2); set_u32(p, rows as u32, 3);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(NQ, rows), size(256, 1));
        Ok(())
    }

    /// Tensor-unit GQA split-K attention for decode (rows = 1) and speculative verify (rows <= 10): q head-major
    /// [NQ][rows][HD] (qs must equal rows), rows attend 0..pos0+r. Each K/V block is read once for all 6 q heads and
    /// all rows. `part` holds nchunks * NKV * rows * NGT * (HD+2) fp32 (nchunks <= 2048 for the engine's buffers).
    /// Q35_GQA_CHK=<keys> overrides the chunk size (multiple of 64).
    /// `attn_gqa` in two halves for batched decode (all sequences' partials in one level, then all combines).
    /// Returns the chunk count the combine needs.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_gqa_partial_only(&mut self, p: &Pass, pos0: usize, rows: usize, cap: usize, scale: f32, q: View, kc: View, vc: View, part: View) -> Result<usize, String> {
        assert!(rows >= 1 && rows * (NQ / NKV) <= 32, "attn_gqa: at most 5 rows");
        let l = pos0 + rows;
        let chk = (l.div_ceil(64)).div_ceil(64).max(1) * 64;
        let nchunks = l.div_ceil(chk);
        let nr = rows * (NQ / NKV);
        let (qm, sg) = if nr <= 16 { (16, 4) } else { (32, 4) };
        let bkv = 64usize;
        let src = format!("#define SG {sg}\n#define QM {qm}\n#define BQ 64\n#define BKV {bkv}\n{}", self.s.flash);
        let pso = self.pso(&format!("attn_gqa_partial_{qm}_{sg}_{bkv}_"), &src, "attn_gqa_partial")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, q, 0); set_view(p, kc, 1); set_view(p, vc, 2); set_view(p, part, 3);
        set_u32(p, cap as u32, 4); set_u32(p, pos0 as u32, 5); set_u32(p, rows as u32, 6); set_u32(p, nchunks as u32, 7);
        set_u32(p, chk as u32, 8); set_f32(p, scale, 9);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(nchunks, NKV), size(sg * 32, 1));
        Ok(nchunks)
    }
    pub fn attn_rows_combine(&mut self, p: &Pass, nchunks: usize, rows: usize, part: View, out: View) -> Result<(), String> {
        let pso = self.pso("attn_rows_combine", self.s.attn, "attn_rows_combine")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, part, 0); set_view(p, out, 1); set_u32(p, nchunks as u32, 2); set_u32(p, rows as u32, 3);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(NQ, rows), size(256, 1));
        Ok(())
    }

    pub fn attn_gqa(&mut self, p: &Pass, pos0: usize, rows: usize, cap: usize, scale: f32, q: View, kc: View, vc: View, part: View, out: View) -> Result<(), String> {
        assert!(rows >= 1 && rows * (NQ / NKV) <= 32, "attn_gqa: at most 5 rows");
        let l = pos0 + rows;
        let chk = std::env::var("Q35_GQA_CHK").ok().and_then(|v| v.parse::<usize>().ok()).filter(|c| c % 64 == 0 && *c > 0)
            .unwrap_or_else(|| {
                // ~64 chunks per kv head (256 threadgroups) is the measured optimum at 16k-128k (chunk sweep in
                // q35-bench-attn: 16k 188 -> 126 us, 64k 547 -> 398, 128k 875 -> 718 vs the old 192-chunk target)
                let nch: usize = std::env::var("Q35_GQA_NCH").ok().and_then(|v| v.parse().ok()).unwrap_or(64);
                (l.div_ceil(nch)).div_ceil(64).max(1) * 64
            });
        let nchunks = l.div_ceil(chk);
        assert!(nchunks <= 2048, "attn_gqa: {nchunks} chunks exceed the partial buffer");
        // query tile height QM (rows = NGT * rows, padded) and simdgroups; Q35_GQA_TILE=qm,sg overrides
        let nr = rows * (NQ / NKV);
        let (qm, sg) = std::env::var("Q35_GQA_TILE").ok().and_then(|v| {
            let a: Vec<usize> = v.split(',').filter_map(|x| x.trim().parse().ok()).collect();
            (a.len() == 2).then(|| (a[0], a[1]))
        }).unwrap_or(if nr <= 16 { (16, 4) } else { (32, 4) });   // a 64-row tile exceeds 32 KB TG memory (hi/lo P)
        // swept (q35-bench-attn): 1-2 rows (16,4) and 3-5 rows (32,4) beat the 64-row/8-simdgroup tile by 1.4-1.6x at
        // 64k-262k (the padded rows cost real tensor-unit time); exactness: q35-gqa-test (rel_rms ~1.5e-3 = bf16 noise)
        assert!(nr <= qm);
        let defs = std::env::var("Q35_GQA_DEFS").map(|v| v.replace(';', "\n") + "\n").unwrap_or_default();
        let bkv: usize = std::env::var("Q35_GQA_BKV").ok().and_then(|v| v.parse().ok()).unwrap_or(64);
        let src = format!("{defs}#define SG {sg}\n#define QM {qm}\n#define BQ 64\n#define BKV {bkv}\n{}", self.s.flash);
        let pso = self.pso(&format!("attn_gqa_partial_{qm}_{sg}_{bkv}_{defs}"), &src, "attn_gqa_partial")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, q, 0); set_view(p, kc, 1); set_view(p, vc, 2); set_view(p, part, 3);
        set_u32(p, cap as u32, 4); set_u32(p, pos0 as u32, 5); set_u32(p, rows as u32, 6); set_u32(p, nchunks as u32, 7);
        set_u32(p, chk as u32, 8); set_f32(p, scale, 9);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(nchunks, NKV), size(sg * 32, 1));
        let pso = self.pso("attn_rows_combine", self.s.attn, "attn_rows_combine")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, part, 0); set_view(p, out, 1); set_u32(p, nchunks as u32, 2); set_u32(p, rows as u32, 3);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(NQ, rows), size(256, 1));
        Ok(())
    }

    pub fn attn_gate(&mut self, p: &Pass, t: usize, attn: View, qproj: View, out: View) -> Result<(), String> {
        let pso = self.pso("attn_gate", self.s.attn, "attn_gate")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, attn, 0); set_view(p, qproj, 1); set_view(p, out, 2);
        p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(24 * 256, t), size(256, 1));
        Ok(())
    }

    // ---- gated delta net ----
    pub fn gdn_gates(&mut self, p: &Pass, t: usize, hv: usize, a: View, b: View, a_log: View, dt_bias: View, g: View, beta: View) -> Result<(), String> {
        let pso = self.pso("gdn_gates", self.s.gdn, "gdn_gates")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, a, 0); set_view(p, b, 1); set_view(p, a_log, 2); set_view(p, dt_bias, 3); set_view(p, g, 4); set_view(p, beta, 5);
        set_u32(p, (t * hv) as u32, 6); set_u32(p, hv as u32, 7);
        p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(t * hv, 1), size(64, 1));
        Ok(())
    }

    /// Causal depthwise conv (k=4) + SiLU with a 3-row state. `tc` = rows per thread chunk.
    /// `mid = Some((buffer, rows))` also snapshots the window after each of the first `rows` rows (speculative rollback).
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_conv(&mut self, p: &Pass, t: usize, c: usize, tc: usize, x: View, state_in: View, w: View, out: View, state_out: View, mid: Option<(View, usize)>) -> Result<(), String> {
        let pso = self.pso("gdn_conv", self.s.gdn, "gdn_conv")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, x, 0); set_view(p, state_in, 1); set_view(p, w, 2); set_view(p, out, 3); set_view(p, state_out, 4);
        set_u32(p, t as u32, 5); set_u32(p, c as u32, 6); set_u32(p, tc as u32, 7);
        if let Some((m, n)) = mid { set_view(p, m, 8); set_u32(p, n as u32, 9); }
        else { set_view(p, state_out, 8); set_u32(p, 0, 9); }
        p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(c, t.div_ceil(tc)), size(128, 1));
        Ok(())
    }

    pub fn gdn_qk_norm(&mut self, p: &Pass, t: usize, cin: usize, hk: usize, qscale: f32, conv: View, out: View) -> Result<(), String> {
        let pso = self.pso("gdn_qk_norm", self.s.gdn, "gdn_qk_norm")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, conv, 0); set_view(p, out, 1); set_u32(p, cin as u32, 2); set_u32(p, hk as u32, 3); set_f32(p, qscale, 4);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(2 * hk, t), size(32, 1));
        Ok(())
    }

    /// `mid = Some((buffer, rows))` also snapshots the fp32 state after each of the first `rows` rows.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_recurrent(&mut self, p: &Pass, t: usize, cin: usize, hk: usize, hv: usize, qkn: View, conv: View, g: View, beta: View, state: View, y: View, mid: Option<(View, usize)>) -> Result<(), String> {
        // prefill (T >= 64, no snapshots): the software-pipelined 12-token-block recurrence (`gdn_pipe.metal`, oMLX's
        // kernel-P design); Q35_GDN_PIPE=0 = the plain per-step kernel
        if t >= 64 && mid.is_none() && std::env::var("Q35_GDN_PIPE").map(|v| v != "0").unwrap_or(true) {
            let pso = self.pso("gdn_recurrent_pipe", self.s.gdnpipe, "gdn_recurrent_pipe")?;
            p.enc.setComputePipelineState(&pso);
            set_view(p, qkn, 0); set_view(p, conv, 1); set_view(p, g, 2); set_view(p, beta, 3); set_view(p, state, 4); set_view(p, y, 5);
            set_u32(p, t as u32, 6); set_u32(p, cin as u32, 7); set_u32(p, hk as u32, 8); set_u32(p, hv as u32, 9);
            p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(128 / 16, hv), size(128, 1));
            return Ok(());
        }
        let dvr = 4usize;
        let src = format!("#define DVR {dvr}\n{}", self.s.gdn);
        let pso = self.pso("gdn_recurrent", &src, "gdn_recurrent")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, qkn, 0); set_view(p, conv, 1); set_view(p, g, 2); set_view(p, beta, 3); set_view(p, state, 4); set_view(p, y, 5);
        set_u32(p, t as u32, 6); set_u32(p, cin as u32, 7); set_u32(p, hk as u32, 8); set_u32(p, hv as u32, 9);
        if let Some((m, n)) = mid { set_view(p, m, 10); set_u32(p, n as u32, 11); }
        else { set_view(p, state, 10); set_u32(p, 0, 11); }
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(128 / (4 * dvr), hv), size(128, 1));
        Ok(())
    }

    /// y[m,n] = x[m,:] . w[n,:] for a dense bf16 weight (the MTP head is not quantized).
    pub fn gemv_bf16(&mut self, p: &Pass, m: usize, n: usize, k: usize, x: View, w: View, y: View) -> Result<(), String> {
        assert!(k % 256 == 0);
        // the multi-row kernel streams the weights once per 8 rows (bit-identical results); Q35_GEMV_1ROW=1 = old per-row kernel
        if std::env::var("Q35_GEMV_1ROW").is_err() {
            let pso = self.pso("gemv_bf16_mr", self.s.misc, "gemv_bf16_mr")?;
            p.enc.setComputePipelineState(&pso);
            set_view(p, x, 0); set_view(p, w, 1); set_view(p, y, 2); set_u32(p, n as u32, 3); set_u32(p, k as u32, 4); set_u32(p, m as u32, 5);
            p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(n.div_ceil(4), m.div_ceil(8)), size(128, 1));
            return Ok(());
        }
        let pso = self.pso("gemv_bf16", self.s.misc, "gemv_bf16")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, x, 0); set_view(p, w, 1); set_view(p, y, 2); set_u32(p, n as u32, 3); set_u32(p, k as u32, 4);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(n.div_ceil(4), m), size(128, 1));
        Ok(())
    }

    /// INT8-activation prefill: per-(row, 64-group) int8 quantization of x [m][k] -> qa (int8 [m][k]) + sr (float2 (scale,
    /// code sum) [m][k/64]).
    pub fn act_quant(&mut self, p: &Pass, m: usize, k: usize, x: View, qa: View, sr: View) -> Result<(), String> {
        assert!(k % 64 == 0);
        let pso = self.pso("act_quant", self.s.densea8f_aq, "act_quant")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, x, 0); set_view(p, qa, 1); set_view(p, sr, 2); set_view(p, sr, 3); set_u32(p, k as u32, 4);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(m, 1), size((k / 8).min(1024), 1));
        Ok(())
    }

    /// INT8-activation GEMM (qwen4_exp's fragment-direct `dense_a8f`, 4-bit g64 here): y[m,n] bf16 = qa[m,:] . dequant(w[n,:]),
    /// int8 x int8 -> int32 tensor ops per 64-group + fp32 affine correction. The weight's transposed (scale, bias) table
    /// is built once and cached. `rb` = 32-row blocks per simdgroup.
    pub fn dense_a8f(&mut self, p: &Pass, rb: usize, w: &QWeight, m: usize, qa: View, sr: View, y: View) -> Result<(), String> {
        let (n, k) = (w.n, w.k);
        assert!((w.bits == 4 || w.bits == 6 || w.bits == 8) && (w.group_size == 64 || w.group_size == 128) && n % 64 == 0 && k % 64 == 0);
        let key = (metal_rt::contents_ptr(w.scales.buf) as usize, w.scales.offset);
        if !self.a8meta.contains_key(&key) { let t = self.dense_a8_meta_build(w)?; self.a8meta.insert(key, t); }
        let src = format!("#define BITS {}\n#define GS {}\n#define RB {rb}\n{}", w.bits, w.group_size, self.s.densea8f);
        let pso = self.pso(&format!("dense_a8f_{}_{}_{rb}", w.bits, w.group_size), &src, "dense_a8f")?;
        p.enc.setComputePipelineState(&pso);
        let tm = self.a8meta.get(&key).unwrap();
        set_view(p, qa, 0); set_view(p, sr, 1); set_wview(p, w, 2); set_view(p, View::new(tm), 3); set_view(p, y, 4);
        set_u32(p, m as u32, 5); set_u32(p, n as u32, 6); set_u32(p, k as u32, 7); set_u32(p, (w.w.offset as u32 & 3) * 8, 8);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(n / 64, m.div_ceil(32 * rb)), size(128, 1));
        Ok(())
    }

    /// Interleaved/transposed (scale, bias) table [G][N][2] for `dense_a8f` (own command buffer, once per weight).
    fn dense_a8_meta_build(&mut self, w: &QWeight) -> Result<Buffer, String> {
        let (n, g) = (w.n, w.k / w.group_size as usize);
        let out = self.dev.alloc(n * g * 2 * 2)?;
        let pso = self.pso("dense_meta_t", &format!("#define BITS {}\n#define GS {}\n#define RB 1\n{}", w.bits, w.group_size, self.s.densea8f), "dense_meta_t")?;
        let p = self.begin()?;
        p.enc.setComputePipelineState(&pso);
        set_view(&p, w.scales, 0); set_view(&p, w.biases, 1); set_view(&p, View::new(&out), 2); set_u32(&p, n as u32, 3); set_u32(&p, g as u32, 4);
        p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(n * g, 1), size(256, 1));
        p.finish()?;
        Ok(out)
    }

    /// Top-`k` (k <= 64) logits of each of `rows` bf16 rows of length `n`, sorted descending (ties: lower index first):
    /// cidx [rows][64] token ids, cval [rows][64] logits (fp32). Lets the CPU sampler skip the full-vocabulary scan.
    pub fn logits_topk(&mut self, p: &Pass, rows: usize, n: usize, k: usize, x: View, cidx: View, cval: View) -> Result<(), String> {
        assert!(k >= 1 && k <= 64);
        let pso = self.pso("logits_topk", self.s.misc, "logits_topk")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, x, 0); set_view(p, cidx, 1); set_view(p, cval, 2); set_u32(p, n as u32, 3); set_u32(p, k as u32, 4);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(rows, 1), size(1024, 1));
        Ok(())
    }

    /// Sample one draft from `logits_topk` row 0 (top-`k`, temperature, top-p) on the GPU and record its exact
    /// distribution in qid/qp [64]; out_tok = the draft (written straight into the next pass's id buffer).
    #[allow(clippy::too_many_arguments)]
    pub fn draft_pick(&mut self, p: &Pass, k: usize, temp: f32, top_p: f32, seed: u32, ctr: u32, ci: View, cv: View, out_tok: View, qid: View, qp: View, map: Option<View>) -> Result<(), String> {
        assert!(k >= 1 && k <= 64);
        let pso = self.pso("draft_pick", self.s.misc, "draft_pick")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, ci, 0); set_view(p, cv, 1); set_view(p, out_tok, 2); set_view(p, qid, 3); set_view(p, qp, 4);
        set_u32(p, k as u32, 5); set_f32(p, temp, 6); set_f32(p, top_p, 7); set_u32(p, seed, 8); set_u32(p, ctr, 9);
        set_view(p, map.unwrap_or(ci), 10); set_u32(p, map.is_some() as u32, 11);
        p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(1, 1), size(1, 1));
        Ok(())
    }

    /// out[0] = map[ci[0]] (greedy draft from a reduced-vocabulary head's top-1 candidate)
    pub fn cand_map(&mut self, p: &Pass, ci: View, map: View, out: View) -> Result<(), String> {
        let pso = self.pso("cand_map", self.s.misc, "cand_map")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, ci, 0); set_view(p, map, 1); set_view(p, out, 2);
        p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(1, 1), size(1, 1));
        Ok(())
    }

    /// out[t, 2d] = a[t] | b[t]
    pub fn concat2(&mut self, p: &Pass, t: usize, d: usize, a: View, b: View, out: View) -> Result<(), String> {
        let pso = self.pso("concat2", self.s.misc, "concat2")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, a, 0); set_view(p, b, 1); set_view(p, out, 2); set_u32(p, d as u32, 3);
        p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(d, t), size(128, 1));
        Ok(())
    }

    /// dst[0..n) = src[0..n) (u32 words).
    pub fn copy(&mut self, p: &Pass, n: usize, src: View, dst: View) -> Result<(), String> {
        let pso = self.pso("copy_u32", self.s.misc, "copy_u32")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, src, 0); set_view(p, dst, 1); set_u32(p, n as u32, 2);
        p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(n, 1), size(256, 1));
        Ok(())
    }

    pub fn gdn_norm_gate(&mut self, p: &Pass, t: usize, hv: usize, eps: f32, y: View, z: View, w: View, out: View) -> Result<(), String> {
        let pso = self.pso("gdn_norm_gate", self.s.gdn, "gdn_norm_gate")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, y, 0); set_view(p, z, 1); set_view(p, w, 2); set_view(p, out, 3); set_u32(p, hv as u32, 4); set_f32(p, eps, 5);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(hv, t), size(32, 1));
        Ok(())
    }
}
