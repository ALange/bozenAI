use super::*;

/// One complete set of shader sources plus its pipeline namespace. The single-user set is `qwen4_moe`; `--concurrency`
/// uses the `qwen4_moe_b` set (its own copies under `qwen4_moe_batch/msl/`, tuned for multi-sequence batches), so batch
/// tuning can never change a single-user pipeline.
pub struct Srcs {
    pub ns: &'static str,
    qmv: &'static str,
    norm: &'static str,
    hc: &'static str,
    bench: &'static str,
    qgemm: &'static str,
    gdn: &'static str,
    attn: &'static str,
    misc: &'static str,
    moep: &'static str,
    gdnpipe: &'static str,
    densea8f: &'static str,
    moea8f: &'static str,
    spnax: &'static str,
    spmma: &'static str,
    moea8: &'static str,
    hcf: &'static str,
    flash: &'static str,
    idx: &'static str,
    idxmma: &'static str,
    moe: &'static str,
    /// batch-only sources (empty in the single-user set)
    qmmtgp: &'static str,
}
pub static SINGLE: Srcs = Srcs {
    ns: "qwen4_moe",
    qmv: include_str!("msl/qmv.metal"),
    norm: include_str!("msl/norm.metal"),
    hc: include_str!("msl/hc.metal"),
    bench: include_str!("msl/bench.metal"),
    qgemm: include_str!("msl/qgemm.metal"),
    gdn: include_str!("msl/gdn.metal"),
    attn: include_str!("msl/attn.metal"),
    misc: include_str!("msl/misc.metal"),
    moep: include_str!("msl/moe_prefill.metal"),
    gdnpipe: include_str!("msl/gdn_pipe.metal"),
    densea8f: include_str!("msl/dense_a8f.metal"),
    moea8f: include_str!("msl/moe_a8f.metal"),
    spnax: include_str!("msl/attn_sparse_nax.metal"),
    spmma: include_str!("msl/attn_sparse_mma.metal"),
    moea8: include_str!("msl/moe_a8.metal"),
    hcf: include_str!("msl/hc_fused.metal"),
    flash: include_str!("msl/attn_flash.metal"),
    idx: include_str!("msl/indexer.metal"),
    idxmma: include_str!("msl/indexer_mma.metal"),
    moe: include_str!("msl/moe.metal"),
    qmmtgp: "",
};
pub static BATCH: Srcs = Srcs {
    ns: "qwen4_moe_b",
    qmv: include_str!("../qwen4_moe_batch/msl/qmv.metal"),
    norm: include_str!("../qwen4_moe_batch/msl/norm.metal"),
    hc: include_str!("../qwen4_moe_batch/msl/hc.metal"),
    bench: include_str!("../qwen4_moe_batch/msl/bench.metal"),
    qgemm: include_str!("../qwen4_moe_batch/msl/qgemm.metal"),
    gdn: include_str!("../qwen4_moe_batch/msl/gdn.metal"),
    attn: include_str!("../qwen4_moe_batch/msl/attn.metal"),
    misc: include_str!("../qwen4_moe_batch/msl/misc.metal"),
    moep: include_str!("../qwen4_moe_batch/msl/moe_prefill.metal"),
    gdnpipe: include_str!("../qwen4_moe_batch/msl/gdn_pipe.metal"),
    densea8f: include_str!("../qwen4_moe_batch/msl/dense_a8f.metal"),
    moea8f: include_str!("../qwen4_moe_batch/msl/moe_a8f.metal"),
    spnax: include_str!("../qwen4_moe_batch/msl/attn_sparse_nax.metal"),
    spmma: include_str!("../qwen4_moe_batch/msl/attn_sparse_mma.metal"),
    moea8: include_str!("../qwen4_moe_batch/msl/moe_a8.metal"),
    hcf: include_str!("../qwen4_moe_batch/msl/hc_fused.metal"),
    flash: include_str!("../qwen4_moe_batch/msl/attn_flash.metal"),
    idx: include_str!("../qwen4_moe_batch/msl/indexer.metal"),
    idxmma: include_str!("../qwen4_moe_batch/msl/indexer_mma.metal"),
    moe: include_str!("../qwen4_moe_batch/msl/moe.metal"),
    qmmtgp: include_str!("../qwen4_moe_batch/msl/qmm_tgp.metal"),
};
/// Image requests (M-RoPE: per-token 3D positions + decode delta; image feature scatter): `qwen4_moe_vlm/msl`.
pub static VISION: Srcs = Srcs {
    ns: "qwen4_moe_v",
    qmv: include_str!("../qwen4_moe_vlm/msl/qmv.metal"),
    norm: include_str!("../qwen4_moe_vlm/msl/norm.metal"),
    hc: include_str!("../qwen4_moe_vlm/msl/hc.metal"),
    bench: include_str!("../qwen4_moe_vlm/msl/bench.metal"),
    qgemm: include_str!("../qwen4_moe_vlm/msl/qgemm.metal"),
    gdn: include_str!("../qwen4_moe_vlm/msl/gdn.metal"),
    attn: include_str!("../qwen4_moe_vlm/msl/attn.metal"),
    misc: include_str!("../qwen4_moe_vlm/msl/misc.metal"),
    moep: include_str!("../qwen4_moe_vlm/msl/moe_prefill.metal"),
    gdnpipe: include_str!("../qwen4_moe_vlm/msl/gdn_pipe.metal"),
    densea8f: include_str!("../qwen4_moe_vlm/msl/dense_a8f.metal"),
    moea8f: include_str!("../qwen4_moe_vlm/msl/moe_a8f.metal"),
    spnax: include_str!("../qwen4_moe_vlm/msl/attn_sparse_nax.metal"),
    spmma: include_str!("../qwen4_moe_vlm/msl/attn_sparse_mma.metal"),
    moea8: include_str!("../qwen4_moe_vlm/msl/moe_a8.metal"),
    hcf: include_str!("../qwen4_moe_vlm/msl/hc_fused.metal"),
    flash: include_str!("../qwen4_moe_vlm/msl/attn_flash.metal"),
    idx: include_str!("../qwen4_moe_vlm/msl/indexer.metal"),
    idxmma: include_str!("../qwen4_moe_vlm/msl/indexer_mma.metal"),
    moe: include_str!("../qwen4_moe_vlm/msl/moe.metal"),
    qmmtgp: "",
};

fn nax_splits() -> usize { std::env::var("NAX_SPLITS").ok().and_then(|v| v.parse().ok()).unwrap_or(16) }
fn attn_ch() -> usize { std::env::var("ATTN_CH").ok().and_then(|v| v.parse().ok()).unwrap_or(128) }


const MOE_TOPK: usize = 8;

/// qmv launch geometry: `rt` output rows per threadgroup, `nsg` simdgroups splitting K.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QmvCfg { pub rt: usize, pub nsg: usize }

/// Default launch geometry, from `SWEEP=1 bozenai bench-qmv` on this machine: keep enough simdgroups in flight
/// (split K when N is small), but never split K beyond what one row's lanes can cover.
pub fn default_qmv_cfg(n: usize, k: usize) -> QmvCfg {
    let mut nsg = if n >= 65536 { 4 } else if n >= 8192 { 2 } else if n >= 4096 { 2 } else if n >= 1024 { 4 } else { 8 };
    let cap = (k / 512).max(1);           // lane-steps of 16 values: 32 lanes * 16 = 512 per simdgroup
    while nsg > cap { nsg /= 2; }
    let rt = if nsg == 1 || n >= 65536 { 2 } else { 1 };
    QmvCfg { rt, nsg }
}

/// Gathered-expert matvec default (many rows in flight already, so split K only mildly).
pub fn default_gather_cfg(_n: usize, k: usize) -> QmvCfg {
    let e = |n: &str, d: usize| std::env::var(n).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    if k >= 2048 { QmvCfg { rt: 1, nsg: 2 } } else { QmvCfg { rt: e("QG_RT", 4), nsg: e("QG_NSG", 1) } }
}

pub struct Kernels {
    pub dev: Device,
    s: &'static Srcs,
    cache: HashMap<String, Pipeline>,
    sink_buf: Option<Buffer>,
    rope: Option<(Buffer, Buffer)>,
    /// batch set: the table bound when no sequence table is set (text sequences)
    null_rope: Option<(Buffer, Buffer)>,
}

/// The batch set's M-RoPE table for text sequences: no prompt table (meta = [0, 0]), so every position is `slot + 0`
/// (exactly the plain rotary position).
fn null_rope(dev: &Device) -> Option<(Buffer, Buffer)> {
    Some((dev.buffer_from_bytes(&[0u8; 12]).ok()?, dev.buffer_from_bytes(&[0u8; 8]).ok()?))
}

impl Kernels {
    pub fn new(dev: Device) -> Self { Self { dev, s: &SINGLE, cache: HashMap::new(), sink_buf: None, rope: None, null_rope: None } }
    /// The concurrency kernel set (separate sources and pipelines).
    pub fn new_batch(dev: Device) -> Self { let null_rope = null_rope(&dev); Self { dev, s: &BATCH, cache: HashMap::new(), sink_buf: None, rope: None, null_rope } }
    pub fn is_batch(&self) -> bool { std::ptr::eq(self.s, &BATCH) }
    /// The vision-request kernel set (separate sources and pipelines; M-RoPE).
    pub fn new_vision(dev: Device) -> Self { Self { dev, s: &VISION, cache: HashMap::new(), sink_buf: None, rope: None, null_rope: None } }
    pub fn is_vision(&self) -> bool { std::ptr::eq(self.s, &VISION) }
    /// hidden[pos[i]][s][:] = feat[i][:] for each hyper-connection stream (image features replace the pad embeddings).
    pub fn vision_scatter(&mut self, p: &Pass, rows: usize, h: usize, hcs: usize, base: usize, feat: View, pos: View, hidden: View) -> Result<(), String> {
        assert!(self.is_vision());
        let pso = self.pso("vision_scatter", self.s.misc, "vision_scatter")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, feat, 0); set_view(p, pos, 1); set_view(p, hidden, 2); set_u32(p, h as u32, 3); set_u32(p, hcs as u32, 4); set_u32(p, base as u32, 5);
        p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(h, rows), size(256, 1));
        Ok(())
    }
    /// M-RoPE inputs of the current sequence (vision set only): per-slot (t, h, w) positions [len][3] i32 and meta [len, delta].
    pub fn set_rope(&mut self, tab: Option<(Buffer, Buffer)>) { self.rope = tab; }
    fn bind_rope(&self, p: &Pass) { if let Some((t, m)) = self.rope.as_ref().or(self.null_rope.as_ref()) { set_view(p, View::new(t), 20); set_view(p, View::new(m), 21); } }

    fn pso(&mut self, key: &str, src: &str, func: &str) -> Result<Pipeline, String> {
        pipeline(&self.dev, &mut self.cache, format!("{}/{key}", self.s.ns), src, func)
    }

    pub fn begin(&self) -> Result<Pass, String> { super::begin(&self.dev) }

    /// y[m,n] = x[m,:] . dequant(W[n,:])  (bf16 in/out, fp32 accumulate)
    pub fn qmv(&mut self, p: &Pass, wt: &QWeight, m: usize, x: View, y: View) -> Result<(), String> {
        self.qmv_cfg(p, default_qmv_cfg(wt.n, wt.k), wt, m, x, y)
    }

    fn qmv_mt_chunk(&mut self, p: &Pass, cfg: QmvCfg, wt: &QWeight, m: usize, x: View, y: View, first: bool) -> Result<(), String> {
        let (bits, gs, n, k) = (wt.bits, wt.group_size, wt.n, wt.k);
        let mt = m.max(1);
        let src = format!("#define BITS {bits}\n#define GS {gs}\n#define RT {}\n#define NSG {}\n#define MT {mt}\n{}", cfg.rt, cfg.nsg, self.s.qmv);
        let pso = self.pso(&format!("qmv{}_{bits}_{gs}_{}_{}_{mt}", if mt > 1 { "mt" } else { "" }, cfg.rt, cfg.nsg), &src, if mt > 1 { "qmv_mt" } else { "qmv" })?;
        p.enc.setComputePipelineState(&pso);
        set_wview(p, wt, 1); set_view(p, x, 0); set_view(p, wt.scales, 2); set_view(p, wt.biases, 3); set_view(p, y, 4);
        set_u32(p, n as u32, 5); set_u32(p, k as u32, 6); set_u32(p, (wt.w.offset as u32 & 3) * 8, 7);
        if first { p.pre(); }
        p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(n.div_ceil(cfg.rt), if mt > 1 { 1 } else { m }), size(cfg.nsg * 32, 1));
        Ok(())
    }

    pub fn qmv_cfg(&mut self, p: &Pass, cfg: QmvCfg, wt: &QWeight, m: usize, x: View, y: View) -> Result<(), String> {
        let (bits, gs, n, k) = (wt.bits, wt.group_size, wt.n, wt.k);
        assert!(bits == 4 || bits == 6 || bits == 8, "bits {bits}");
        assert!(k % 16 == 0 && k % gs as usize == 0);
        if self.is_batch() && m > 8 && m <= 64 && (gs == 64 || gs == 128) && n % 32 == 0 && n >= 4096 && k % 64 == 0 && std::env::var("BATCH_NO_TGP").is_err() {
            // batched decode: tensor-unit tile GEMM (32|64 x 32 x 64); weights dequantized once per tile for all rows
            let (bm, bn, bk, wm, wn) = (if m <= 32 { 32 } else { 64 }, 32, 64, if m <= 32 { 1 } else { 2 }, 1);
            let v4 = bits == 4 && wt.w.offset % 16 == 0 && (bn * bk / (wm * wn * 32)) >= 32;
            let pf = bits == 4 && wt.w.offset % 16 == 0 && (bn * bk == wm * wn * 32 * 32 || bn * bk == wm * wn * 32 * 16);
            let v4d = format!("{}{}", if v4 { "#define QT_V4 1\n" } else { "" }, if pf { "#define QT_PF 1\n" } else { "" });
            let src = format!("{v4d}#define BITS {bits}\n#define GS {gs}\n#define BM {bm}\n#define BN {bn}\n#define BK {bk}\n#define SG {}\n#define QT_BM {bm}\n#define QT_BN {bn}\n#define QT_BK {bk}\n#define QT_WM {wm}\n#define QT_WN {wn}\n{}", wm * wn, self.s.qmmtgp);
            let pso = self.pso(&format!("qmm_tgp_{bits}_{gs}_{bm}_{bn}_{bk}_{wm}_{wn}_{v4}_{pf}"), &src, "qmm_tgp")?;
            p.enc.setComputePipelineState(&pso);
            set_view(p, x, 0); set_wview(p, wt, 1); set_view(p, wt.scales, 2); set_view(p, wt.biases, 3); set_view(p, y, 4);
            set_u32(p, m as u32, 5); set_u32(p, n as u32, 6); set_u32(p, k as u32, 7); set_u32(p, (wt.w.offset as u32 & 3) * 8, 8);
            p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(n / bn, m.div_ceil(bm)), size(wm * wn * 32, 1));
            return Ok(());
        }
        if self.is_batch() && m > 8 && m <= 32 && std::env::var("BATCH_QMV_CHUNKS").is_err() && std::env::var("BATCH_QMV_WIDE").is_ok() {
            // batched decode: one wide multi-row matvec (weights dequantized once for all rows)
            let nsg = if k >= 2048 { std::env::var("BATCH_QW_NSG").ok().and_then(|v| v.parse().ok()).unwrap_or(4) } else { 2 };
            let src = format!("#define QMV_WIDE 1\n#define BITS {bits}\n#define GS {gs}\n#define RT 1\n#define NSG {nsg}\n#define MT {m}\n{}", self.s.qmv);
            let pso = self.pso(&format!("qmv_wide_{bits}_{gs}_{nsg}_{m}"), &src, "qmv_wide")?;
            p.enc.setComputePipelineState(&pso);
            set_wview(p, wt, 1); set_view(p, x, 0); set_view(p, wt.scales, 2); set_view(p, wt.biases, 3); set_view(p, y, 4);
            set_u32(p, n as u32, 5); set_u32(p, k as u32, 6); set_u32(p, (wt.w.offset as u32 & 3) * 8, 7);
            p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(n, 1), size(nsg * 32, 1));
            return Ok(());
        }
        if self.is_batch() && m > 8 && m <= 64 {
            // batched decode: balanced chunks of <= 8 rows, each a multi-row matvec, all in one level (disjoint outputs)
            let nc = m.div_ceil(8); let base = m / nc; let extra = m % nc;
            let mut r0 = 0;
            for c in 0..nc {
                let rows = base + (c < extra) as usize;
                let xv = View { buf: x.buf, offset: x.offset + r0 * k * 2 };
                let yv = View { buf: y.buf, offset: y.offset + r0 * n * 2 };
                self.qmv_mt_chunk(p, cfg, wt, rows, xv, yv, c == 0)?;
                r0 += rows;
            }
            return Ok(());
        }
        let mt = if m >= 2 && m <= 8 && std::env::var("BOZEN_NO_QMVMT").is_err() { m } else { 1 };
        let src = format!("#define BITS {bits}\n#define GS {gs}\n#define RT {}\n#define NSG {}\n#define MT {mt}\n{}", cfg.rt, cfg.nsg, self.s.qmv);
        let pso = self.pso(&format!("qmv{}_{bits}_{gs}_{}_{}_{mt}", if mt > 1 { "mt" } else { "" }, cfg.rt, cfg.nsg), &src, if mt > 1 { "qmv_mt" } else { "qmv" })?;
        p.enc.setComputePipelineState(&pso);
        set_wview(p, wt, 1); set_view(p, x, 0); set_view(p, wt.scales, 2); set_view(p, wt.biases, 3); set_view(p, y, 4);
        set_u32(p, n as u32, 5); set_u32(p, k as u32, 6); set_u32(p, (wt.w.offset as u32 & 3) * 8, 7);
        let rows_y = if mt > 1 { 1 } else { m };
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(n.div_ceil(cfg.rt), rows_y), size(cfg.nsg * 32, 1));
        Ok(())
    }

    /// Qwen4 RMSNorm over groups of `group` elements of each length-`d` row: y = x*rsqrt(mean(x^2)+eps)*(1+w)
    pub fn rmsnorm(&mut self, p: &Pass, m: usize, d: usize, group: usize, eps: f32, x: View, w: View, y: View) -> Result<(), String> {
        assert!(d % group == 0);
        let pso = self.pso("rmsnorm_q4", self.s.norm, "rmsnorm_q4")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, x, 0); set_view(p, w, 1); set_view(p, y, 2);
        set_u32(p, d as u32, 3); set_u32(p, group as u32, 4); set_f32(p, eps, 5);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(d / group, m), size(256, 1));
        Ok(())
    }

    /// hyper += branch * injw (in place) fused with the HC RMSNorm. t rows, H = 2048, 4 streams.
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_inject(&mut self, p: &Pass, t: usize, eps: f32, hyper: View, branch: View, injw: View, w: View, normed: View) -> Result<(), String> {
        let pso = self.pso("rmsnorm_inject", self.s.norm, "rmsnorm_inject")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, hyper, 0); set_view(p, branch, 1); set_view(p, injw, 2); set_view(p, w, 3); set_view(p, normed, 4); set_f32(p, eps, 5);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(4, t), size(512, 1));
        Ok(())
    }

    /// rmsnorm_inject with the MoE combine folded in (branch computed from expert outputs, scores, shared output and its gate).
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_inject_moe(&mut self, p: &Pass, t: usize, eps: f32, hyper: View, down: View, scores: View, shared: View, sgate: View, injw: View, w: View, normed: View) -> Result<(), String> {
        let pso = self.pso("rmsnorm_inject_moe", self.s.norm, "rmsnorm_inject_moe")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, hyper, 0); set_view(p, down, 1); set_view(p, scores, 2); set_view(p, shared, 3); set_view(p, sgate, 4); set_view(p, injw, 5); set_view(p, w, 6); set_view(p, normed, 7); set_f32(p, eps, 8);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(4, t), size(512, 1));
        Ok(())
    }

    pub fn hc_activate(&mut self, p: &Pass, n: usize, hc: u32, x: View, y: View) -> Result<(), String> {
        let pso = self.pso("hc_activate", self.s.hc, "hc_activate")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, x, 0); set_view(p, y, 1); set_u32(p, n as u32, 2); set_f32(p, 1.0 / hc as f32, 3);
        p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(n, 1), size(256, 1));
        Ok(())
    }

    pub fn hc_inj_gate(&mut self, p: &Pass, n: usize, hc: u32, x: View, y: View) -> Result<(), String> {
        let pso = self.pso("hc_inj_gate", self.s.hc, "hc_inj_gate")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, x, 0); set_view(p, y, 1); set_u32(p, n as u32, 2); set_f32(p, 1.0 / hc as f32, 3);
        p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(n, 1), size(256, 1));
        Ok(())
    }

    /// mixed[m,j] = mean over streams of sigmoid(p) * normed
    pub fn hc_mix(&mut self, p: &Pass, m: usize, h: usize, hc: u32, proj: View, normed: View, out: View) -> Result<(), String> {
        let pso = self.pso("hc_mix", self.s.hc, "hc_mix")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, proj, 0); set_view(p, normed, 1); set_view(p, out, 2); set_u32(p, h as u32, 3); set_u32(p, hc, 4);
        p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(h, m), size(256, 1));
        Ok(())
    }

    /// out[m,s,j] = hyper[m,s,j] + branch[m,j] * injw[m,s]
    pub fn hc_inject(&mut self, p: &Pass, m: usize, h: usize, hc: u32, branch: View, hyper: View, injw: View, out: View) -> Result<(), String> {
        let pso = self.pso("hc_inject", self.s.hc, "hc_inject")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, branch, 0); set_view(p, hyper, 1); set_view(p, injw, 2); set_view(p, out, 3); set_u32(p, h as u32, 4); set_u32(p, hc, 5);
        p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(h, m), size(256, 1));
        Ok(())
    }
    /// Expert-gathered quantized matvec. `wt` holds stacked per-expert matrices ([E, n, k]); `wt.n`/`wt.k` are per-expert.
    /// Output row r in 0..rows uses expert inds[r] and input row r/xdiv.
    pub fn qmv_gather(&mut self, p: &Pass, wt: &QWeight, rows: usize, xdiv: u32, inds: View, x: View, y: View) -> Result<(), String> {
        self.qmv_gather_cfg(p, default_gather_cfg(wt.n, wt.k), wt, rows, xdiv, inds, x, y)
    }

    pub fn qmv_gather_cfg(&mut self, p: &Pass, cfg: QmvCfg, wt: &QWeight, rows: usize, xdiv: u32, inds: View, x: View, y: View) -> Result<(), String> {
        let (bits, gs, n, k) = (wt.bits, wt.group_size, wt.n, wt.k);
        if bits == 4 && k == 512 && std::env::var("BOZEN_NO_K512").is_err() {
            let e = |n: &str, d: usize| std::env::var(n).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
            let (rt, msg) = (e("K512_RT", 4), e("K512_MSG", 2));
            let src = format!("#define BITS 4\n#define GS {gs}\n#define RT {rt}\n#define NSG 1\n#define MSG {msg}\n{}", self.s.qmv);
            let pso = self.pso(&format!("qmvg_k512_{gs}_{rt}_{msg}"), &src, "qmv_gather_k512")?;
            p.enc.setComputePipelineState(&pso);
            set_wview(p, wt, 1); set_view(p, x, 0); set_view(p, wt.scales, 2); set_view(p, wt.biases, 3); set_view(p, y, 4);
            set_u32(p, n as u32, 5); set_u32(p, k as u32, 6); set_view(p, inds, 7); set_u32(p, xdiv, 8); set_u32(p, (wt.w.offset as u32 & 3) * 8, 9);
            p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(n.div_ceil(rt * msg), rows), size(msg * 32, 1));
            return Ok(());
        }
        assert!(bits == 4 || bits == 6 || bits == 8, "bits {bits}");
        let ws = (bits == 4 && std::env::var("BOZEN_NO_WSTRIDE").is_err()) as u32;
        let msg: usize = if cfg.nsg == 1 { std::env::var("QG_MSG").ok().and_then(|v| v.parse().ok()).unwrap_or(1) } else { 1 };
        let src = format!("#define BITS {bits}\n#define GS {gs}\n#define RT {}\n#define NSG {}\n#define WSTRIDE {ws}\n#define MSG {msg}\n{}", cfg.rt, cfg.nsg, self.s.qmv);
        let pso = self.pso(&format!("qmvg_{bits}_{gs}_{}_{}_{ws}_{msg}", cfg.rt, cfg.nsg), &src, "qmv_gather")?;
        p.enc.setComputePipelineState(&pso);
        set_wview(p, wt, 1); set_view(p, x, 0); set_view(p, wt.scales, 2); set_view(p, wt.biases, 3); set_view(p, y, 4);
        set_u32(p, n as u32, 5); set_u32(p, k as u32, 6); set_view(p, inds, 7); set_u32(p, xdiv, 8); set_u32(p, (wt.w.offset as u32 & 3) * 8, 9);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(n.div_ceil(cfg.rt * msg), rows), size(cfg.nsg * msg * 32, 1));
        Ok(())
    }

    /// Fused gate+up+SwiGLU matvec. With `inds` (expert-stacked weights): row r uses expert inds[r] and input row r/xdiv.
    #[allow(clippy::too_many_arguments)]
    pub fn qmv_gate_up(&mut self, p: &Pass, gate: &QWeight, up: &QWeight, rows: usize, xdiv: u32, inds: Option<View>, x: View, y: View) -> Result<(), String> {
        assert!(gate.n == up.n && gate.k == up.k && gate.k % 16 == 0);
        let nsg = if gate.k >= 2048 { 2 } else { 1 };
        let gather = inds.is_some() as u32;
        let grt: usize = std::env::var("QGU_RT").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
        let ws = (gate.bits == 4 && up.bits == 4 && std::env::var("BOZEN_NO_WSTRIDE").is_err()) as u32;
        let src = format!("#define BITS {}\n#define GS {}\n#define BITS2 {}\n#define GS2 {}\n#define NSG {nsg}\n#define GATHER {gather}\n#define RT 1\n#define GRT {grt}\n#define WSTRIDE {ws}\n{}", gate.bits, gate.group_size, up.bits, up.group_size, self.s.qmv);
        let pso = self.pso(&format!("qmv_gate_up_{}_{}_{}_{}_{nsg}_{gather}_{grt}_{ws}", gate.bits, gate.group_size, up.bits, up.group_size), &src, "qmv_gate_up")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, x, 0);
        set_wview(p, gate, 1); set_view(p, gate.scales, 2); set_view(p, gate.biases, 3);
        set_wview(p, up, 4); set_view(p, up.scales, 5); set_view(p, up.biases, 6);
        set_view(p, y, 7); set_u32(p, gate.n as u32, 8); set_u32(p, gate.k as u32, 9);
        let dummy = x;
        set_view(p, inds.unwrap_or(dummy), 10); set_u32(p, xdiv, 11);
        set_u32(p, (gate.w.offset as u32 & 3) * 8, 12); set_u32(p, (up.w.offset as u32 & 3) * 8, 13);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(gate.n.div_ceil(grt), rows), size(nsg * 32, 1));
        Ok(())
    }

    /// Dense bf16 matvec y[m,n] = x[m,:] . w[n,:]
    pub fn gemv_bf16(&mut self, p: &Pass, m: usize, n: usize, k: usize, x: View, w: View, y: View) -> Result<(), String> {
        assert!(k % 128 == 0);
        let pso = self.pso("gemv_bf16", self.s.moe, "gemv_bf16")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, x, 0); set_view(p, w, 1); set_view(p, y, 2); set_u32(p, n as u32, 3); set_u32(p, k as u32, 4);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(n.div_ceil(4), m), size(128, 1));
        Ok(())
    }

    /// softmax + top-k + renormalize. inds: i32 [m, topk]; scores: bf16 [m, topk].
    pub fn router_topk(&mut self, p: &Pass, m: usize, experts: usize, topk: usize, logits: View, inds: View, scores: View) -> Result<(), String> {
        assert!(experts <= 512 && topk <= 32);
        let pso = self.pso("router_topk", self.s.moe, "router_topk")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, logits, 0); set_view(p, inds, 1); set_view(p, scores, 2); set_u32(p, experts as u32, 3); set_u32(p, topk as u32, 4);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(m, 1), size(512, 1));
        Ok(())
    }

    pub fn swiglu(&mut self, p: &Pass, n: usize, gate: View, up: View, out: View) -> Result<(), String> {
        let pso = self.pso("swiglu", self.s.moe, "swiglu")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, gate, 0); set_view(p, up, 1); set_view(p, out, 2); set_u32(p, n as u32, 3);
        p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(n, 1), size(256, 1));
        Ok(())
    }

    pub fn moe_combine(&mut self, p: &Pass, m: usize, n: usize, topk: usize, down: View, scores: View, shared: View, sgate: View, out: View) -> Result<(), String> {
        let pso = self.pso("moe_combine", self.s.moe, "moe_combine")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, down, 0); set_view(p, scores, 1); set_view(p, shared, 2); set_view(p, sgate, 3); set_view(p, out, 4);
        set_u32(p, n as u32, 5); set_u32(p, topk as u32, 6);
        p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(n, m), size(256, 1));
        Ok(())
    }

    /// Streaming read of `bytes` to measure achievable memory bandwidth with a given unroll / threadgroup size.
    pub fn bench_read(&mut self, p: &Pass, bytes: usize, unroll: usize, tg: usize, buf: View, out: View) -> Result<(), String> {
        let src = format!("#define UNROLL {unroll}\n{}", self.s.bench);
        let pso = self.pso(&format!("bench_read_{unroll}"), &src, "bench_read")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, buf, 0); set_view(p, out, 1); set_u32(p, (bytes / 16) as u32, 2);
        p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(bytes / 16 / unroll, 1), size(tg, 1));
        Ok(())
    }

    /// Dense bf16 GEMM through Metal 4 tensor ops: C[m,n] = A[m,:] . B[n,:] (bench / reference).
    pub fn gemm_mpp(&mut self, p: &Pass, bm: usize, bn: usize, sg: usize, m: usize, n: usize, k: usize, a: View, b: View, c: View) -> Result<(), String> {
        let src = format!("#define GEMM_MPP\n#define BM {bm}\n#define BN {bn}\n#define SG {sg}\n{}", self.s.bench);
        let pso = self.pso(&format!("gemm_mpp_{bm}_{bn}_{sg}"), &src, "gemm_mpp")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, a, 0); set_view(p, b, 1); set_view(p, c, 2); set_u32(p, m as u32, 3); set_u32(p, n as u32, 4); set_u32(p, k as u32, 5);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(n.div_ceil(bn), m.div_ceil(bm)), size(sg * 32, 1));
        Ok(())
    }

    /// Prefill GEMM on the tensor units: y[m,n] = x[m,:] . dequant(W[n,:]). Requires n % bn == 0 and k % bk == 0;
    /// activation/output buffers should be allocated with rows padded to a multiple of `bm`.
    pub fn qgemm(&mut self, p: &Pass, cfg: QGemmCfg, wt: &QWeight, m: usize, x: View, y: View) -> Result<(), String> {
        let (bits, gs, n, k) = (wt.bits, wt.group_size, wt.n, wt.k);
        assert!(bits == 4 || bits == 6 || bits == 8);
        assert!(n % cfg.bn == 0 && k % cfg.bk == 0 && cfg.bk % 32 == 0 && gs as usize % 32 == 0);
        let extra = std::env::var("QGEMM_DEFS").unwrap_or_default();
        let src = format!("{extra}\n#define BITS {bits}\n#define GS {gs}\n#define BM {}\n#define BN {}\n#define BK {}\n#define SG {}\n{}", cfg.bm, cfg.bn, cfg.bk, cfg.sg, self.s.qgemm);
        let pso = self.pso(&format!("qgemm_{bits}_{gs}_{}_{}_{}_{}_{extra}", cfg.bm, cfg.bn, cfg.bk, cfg.sg), &src, "qgemm")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, x, 0); set_wview(p, wt, 1); set_view(p, wt.scales, 2); set_view(p, wt.biases, 3); set_view(p, y, 4);
        set_u32(p, m as u32, 5); set_u32(p, n as u32, 6); set_u32(p, k as u32, 7); set_u32(p, (wt.w.offset as u32 & 3) * 8, 8);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(n / cfg.bn, m.div_ceil(cfg.bm)), size(cfg.sg * 32, 1));
        Ok(())
    }
    /// Split-K variant of `qgemm`: partial fp32 sums of K-slice z go to part[z][m][n] (grid z = splits). Reduced by `hc_activate_sk`.
    #[allow(clippy::too_many_arguments)]
    pub fn qgemm_splitk(&mut self, p: &Pass, cfg: QGemmCfg, splits: usize, wt: &QWeight, m: usize, x: View, part: View) -> Result<(), String> {
        let (bits, gs, n, k) = (wt.bits, wt.group_size, wt.n, wt.k);
        assert!(n % cfg.bn == 0 && (k / splits) % cfg.bk == 0 && k % splits == 0 && cfg.bk % 32 == 0);
        let src = format!("#define SPLITK {splits}\n#define BITS {bits}\n#define GS {gs}\n#define BM {}\n#define BN {}\n#define BK {}\n#define SG {}\n{}", cfg.bm, cfg.bn, cfg.bk, cfg.sg, self.s.qgemm);
        let pso = self.pso(&format!("qgemm_sk{splits}_{bits}_{gs}_{}_{}_{}_{}", cfg.bm, cfg.bn, cfg.bk, cfg.sg), &src, "qgemm")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, x, 0); set_wview(p, wt, 1); set_view(p, wt.scales, 2); set_view(p, wt.biases, 3); set_view(p, part, 4);
        set_u32(p, m as u32, 5); set_u32(p, n as u32, 6); set_u32(p, k as u32, 7); set_u32(p, (wt.w.offset as u32 & 3) * 8, 8);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(MTLSize { width: n / cfg.bn, height: m.div_ceil(cfg.bm), depth: splits }, size(cfg.sg * 32, 1));
        Ok(())
    }

    pub fn hc_activate_sk(&mut self, p: &Pass, n: usize, hc: u32, splits: usize, part: View, y: View) -> Result<(), String> {
        let pso = self.pso("hc_activate_sk", self.s.hc, "hc_activate_sk")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, part, 0); set_view(p, y, 1); set_u32(p, n as u32, 2); set_f32(p, 1.0 / hc as f32, 3); set_u32(p, splits as u32, 4);
        p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(n, 1), size(256, 1));
        Ok(())
    }

    /// Hyper-connection up projection fused with the stream mix: out[m, j] = mean_s bf16(sigmoid(u[m, s*2048 + j]) * normed[m, s*2048 + j]),
    /// u = x[m,:] . dequant(W[n,:]) for the 8192-row weight (K = 256). Requires cfg.bn == 64.
    pub fn qgemm_mix(&mut self, p: &Pass, cfg: QGemmCfg, wt: &QWeight, m: usize, x: View, normed: View, out: View) -> Result<(), String> {
        let (bits, gs) = (wt.bits, wt.group_size);
        assert!(wt.n == 8192 && cfg.bn == 64 && wt.k % cfg.bk == 0 && cfg.bk % 32 == 0 && gs as usize % 32 == 0);
        let src = format!("#define MIX\n#define BITS {bits}\n#define GS {gs}\n#define BM {}\n#define BN {}\n#define BK {}\n#define SG {}\n{}", cfg.bm, cfg.bn, cfg.bk, cfg.sg, self.s.qgemm);
        let pso = self.pso(&format!("qgemm_mix_{bits}_{gs}_{}_{}_{}", cfg.bm, cfg.bk, cfg.sg), &src, "qgemm")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, x, 0); set_wview(p, wt, 1); set_view(p, wt.scales, 2); set_view(p, wt.biases, 3); set_view(p, out, 4);
        set_u32(p, m as u32, 5); set_u32(p, wt.n as u32, 6); set_u32(p, wt.k as u32, 7); set_u32(p, (wt.w.offset as u32 & 3) * 8, 8);
        set_view(p, normed, 9); set_view(p, out, 10);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(2048 / 16, m.div_ceil(cfg.bm)), size(cfg.sg * 32, 1));
        Ok(())
    }
    // ---- embedding / head / PLE ----
    /// 8-bit quantized embedding row gather, tiled `hc` times: out[t, s*h + i].
    pub fn embed_tile(&mut self, p: &Pass, t: usize, h: usize, hc: usize, wt: &QWeight, ids: View, out: View) -> Result<(), String> {
        assert!(wt.bits == 8);
        let src = format!("#define GS {}\n{}", wt.group_size, self.s.misc);
        let pso = self.pso(&format!("embed_tile_{}", wt.group_size), &src, "embed_tile")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, ids, 0); set_wview(p, wt, 1); set_view(p, wt.scales, 2); set_view(p, wt.biases, 3); set_view(p, out, 4);
        set_u32(p, h as u32, 5); set_u32(p, hc as u32, 6); set_u32(p, (wt.w.offset as u32 & 3) * 8, 7);
        p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(h / 4, t), size(128, 1));
        Ok(())
    }

    pub fn argmax_map(&mut self, p: &Pass, n: usize, x: View, map: View, out: View) -> Result<(), String> {
        let src = format!("#define GS 64\n#define DIL 3\n{}", self.s.misc);
        let pso = self.pso("argmax_map", &src, "argmax_map")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, x, 0); set_view(p, out, 1); set_u32(p, n as u32, 2); set_view(p, map, 3);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(1, 1), size(1024, 1));
        Ok(())
    }

    pub fn argmax_bf16(&mut self, p: &Pass, n: usize, x: View, out: View) -> Result<(), String> {
        let src = format!("#define GS 64\n#define DIL 3\n{}", self.s.misc);
        let pso = self.pso("argmax_bf16", &src, "argmax_bf16")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, x, 0); set_view(p, out, 1); set_u32(p, n as u32, 2);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(1, 1), size(1024, 1));
        Ok(())
    }

    pub fn ple_gated(&mut self, p: &Pass, t: usize, h: usize, hc: usize, keys: View, queries: View, values: View, gated: View) -> Result<(), String> {
        let src = format!("#define GS 64\n#define DIL 3\n{}", self.s.misc);
        let pso = self.pso("ple_gated", &src, "ple_gated")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, keys, 0); set_view(p, queries, 1); set_view(p, values, 2); set_view(p, gated, 3); set_u32(p, h as u32, 4); set_u32(p, hc as u32, 5);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(hc, t), size(32, 1));
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ple_conv(&mut self, p: &Pass, t: usize, c: usize, x: View, state_in: View, w: View, res: View, out: View, state_out: View, mid: Option<View>, nmid: usize) -> Result<(), String> {
        let src = format!("#define GS 64\n#define DIL 3\n{}", self.s.misc);
        let pso = self.pso("ple_conv", &src, "ple_conv")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, x, 0); set_view(p, state_in, 1); set_view(p, w, 2); set_view(p, res, 3); set_view(p, out, 4); set_view(p, state_out, 5);
        set_u32(p, t as u32, 6); set_u32(p, c as u32, 7);
        set_view(p, mid.unwrap_or(state_out), 8); set_u32(p, if mid.is_some() { nmid as u32 } else { 0 }, 9);
        p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(c, 1), size(128, 1));
        Ok(())
    }

    // ---- generalized speculative round kernels ----
    pub fn specn_prep(&mut self, p: &Pass, state: View, ids: View, r: usize) -> Result<(), String> {
        let pso = self.misc_pso("specn_prep")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, state, 0); set_view(p, ids, 1); set_u32(p, r as u32, 2);
        p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(8, 1), size(8, 1));
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    pub fn specn_decide(&mut self, p: &Pass, tok: View, state: View, ctrl: View, ring: View, mtp_ids: View, ring_size: u32, r: usize) -> Result<(), String> {
        let pso = self.misc_pso("specn_decide")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, tok, 0); set_view(p, state, 1); set_view(p, ctrl, 2); set_view(p, ring, 3); set_view(p, mtp_ids, 4); set_u32(p, ring_size, 5); set_u32(p, r as u32, 6);
        p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(1, 1), size(1, 1));
        Ok(())
    }
    /// Top-`k` (<= 64) logits of each of `rows` rows: cidx [rows][64] u32, cval [rows][64] f32, sorted descending.
    pub fn logits_topk(&mut self, p: &Pass, rows: usize, n: usize, k: usize, x: View, cidx: View, cval: View) -> Result<(), String> {
        assert!(k >= 1 && k <= 64);
        let pso = self.misc_pso("logits_topk")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, x, 0); set_view(p, cidx, 1); set_view(p, cval, 2); set_u32(p, n as u32, 3); set_u32(p, k as u32, 4);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(rows, 1), size(1024, 1));
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    pub fn specn_decide_sample(&mut self, p: &Pass, cidx: View, cval: View, state: View, ctrl: View, ring: View, mtp_ids: View, ring_size: u32, r: usize, k: usize, temp: f32, top_p: f32, seed: u32) -> Result<(), String> {
        let pso = self.misc_pso("specn_decide_sample")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, cidx, 0); set_view(p, cval, 1); set_view(p, state, 2); set_view(p, ctrl, 3); set_view(p, ring, 4); set_view(p, mtp_ids, 5);
        set_u32(p, ring_size, 6); set_u32(p, r as u32, 7); set_u32(p, k as u32, 8); set_f32(p, temp, 9); set_f32(p, top_p, 10); set_u32(p, seed, 11);
        p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(1, 1), size(1, 1));
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    pub fn draft_pick(&mut self, p: &Pass, rows: usize, k: usize, temp: f32, top_p: f32, seed: u32, salt: u32, cidx: View, cval: View, map: View, out_tok: View, qid: View, qp: View, ctrl: View) -> Result<(), String> {
        let pso = self.misc_pso("draft_pick")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, cidx, 0); set_view(p, cval, 1); set_view(p, map, 2); set_view(p, out_tok, 3); set_view(p, qid, 4); set_view(p, qp, 5);
        set_u32(p, k as u32, 6); set_f32(p, temp, 7); set_f32(p, top_p, 8); set_u32(p, seed, 9); set_view(p, ctrl, 10); set_u32(p, salt, 11); set_u32(p, rows as u32, 12);
        p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(rows, 1), size(rows, 1));
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    pub fn q_copy(&mut self, p: &Pass, qid: View, qp: View, sid: View, sp: View, ctrl: View, use_a: bool, row: u32, slot: u32) -> Result<(), String> {
        let pso = self.misc_pso("q_copy")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, qid, 0); set_view(p, qp, 1); set_view(p, sid, 2); set_view(p, sp, 3); set_view(p, ctrl, 4); set_u32(p, use_a as u32, 5); set_u32(p, row, 6); set_u32(p, slot, 7);
        p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(64, 1), size(64, 1));
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    pub fn specn_decide_sampleq(&mut self, p: &Pass, cidx: View, cval: View, state: View, ctrl: View, ring: View, mtp_ids: View, ring_size: u32, r: usize, k: usize, temp: f32, top_p: f32, seed: u32, sid: View, sq: View) -> Result<(), String> {
        let pso = self.misc_pso("specn_decide_sampleq")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, cidx, 0); set_view(p, cval, 1); set_view(p, state, 2); set_view(p, ctrl, 3); set_view(p, ring, 4); set_view(p, mtp_ids, 5);
        set_u32(p, ring_size, 6); set_u32(p, r as u32, 7); set_u32(p, k as u32, 8); set_f32(p, temp, 9); set_f32(p, top_p, 10); set_u32(p, seed, 11); set_view(p, sid, 12); set_view(p, sq, 13);
        p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(1, 1), size(1, 1));
        Ok(())
    }
    pub fn q_onehot(&mut self, p: &Pass, state: View, sid: View, sq: View, slot: u32) -> Result<(), String> {
        let pso = self.misc_pso("q_onehot")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, state, 0); set_view(p, sid, 1); set_view(p, sq, 2); set_u32(p, slot, 3);
        p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(64, 1), size(64, 1));
        Ok(())
    }
    pub fn specn_finish(&mut self, p: &Pass, mtp_tok: View, state: View, ctrl: View) -> Result<(), String> {
        let pso = self.misc_pso("specn_finish")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, mtp_tok, 0); set_view(p, state, 1); set_view(p, ctrl, 2);
        p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(1, 1), size(1, 1));
        Ok(())
    }
    pub fn specn_pick_hidden(&mut self, p: &Pass, hid: View, dst: View, ctrl: View) -> Result<(), String> {
        let pso = self.misc_pso("specn_pick_hidden")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, hid, 0); set_view(p, dst, 1); set_view(p, ctrl, 2);
        p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(4096, 1), size(256, 1));
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    pub fn specn_chain_in(&mut self, p: &Pass, state: View, ids1: View, ctrl: View, ctrl2: View, j: u32, off: u32) -> Result<(), String> {
        let pso = self.misc_pso("specn_chain_in")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, state, 0); set_view(p, ids1, 1); set_view(p, ctrl, 2); set_view(p, ctrl2, 3); set_u32(p, j, 4); set_u32(p, off, 5);
        p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(1, 1), size(1, 1));
        Ok(())
    }
    pub fn specn_chain_out(&mut self, p: &Pass, tok: View, state: View, j: u32) -> Result<(), String> {
        let pso = self.misc_pso("specn_chain_out")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, tok, 0); set_view(p, state, 1); set_u32(p, j, 2);
        p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(1, 1), size(1, 1));
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    pub fn copy_u32_sel(&mut self, p: &Pass, n: usize, stride: usize, d: usize, src: View, dst: View, ctrl: View) -> Result<(), String> {
        let pso = self.misc_pso("copy_u32_sel")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, src, 0); set_view(p, dst, 1); set_u32(p, n as u32, 2); set_u32(p, stride as u32, 3); set_u32(p, d as u32, 4); set_view(p, ctrl, 5);
        p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(n, 1), size(256, 1));
        Ok(())
    }
    pub fn ple_ctx_selectn(&mut self, p: &Pass, ctxs: View, ctx: View, ctrl: View) -> Result<(), String> {
        let pso = self.misc_pso("ple_ctx_selectn")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, ctxs, 0); set_view(p, ctx, 1); set_view(p, ctrl, 2);
        p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(1, 1), size(1, 1));
        Ok(())
    }


    /// Decode-token PLE gather on the GPU (see misc.metal). `shards` = the (<=10) shard buffers holding the tables.
    #[allow(clippy::too_many_arguments)]
    pub fn ple_decode(&mut self, p: &Pass, tok_buf: View, tab: View, tens: View, ctx: View, emb: View, tok_index: u32, shards: &[Buffer]) -> Result<(), String> {
        self.ple_decode_ex(p, tok_buf, tab, tens, ctx, ctx, emb, 0, tok_index, shards)
    }

    /// ctx_in -> ctx_out (may alias); embedding row written at element offset `emb_off`.
    #[allow(clippy::too_many_arguments)]
    pub fn ple_decode_ex(&mut self, p: &Pass, tok_buf: View, tab: View, tens: View, ctx: View, ctx_out: View, emb: View, emb_off: u32, tok_index: u32, shards: &[Buffer]) -> Result<(), String> {
        assert!(shards.len() <= 10);
        let src = format!("#define GS 64\n#define DIL 3\n{}", self.s.misc);
        let pso = self.pso("ple_decode", &src, "ple_decode")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, tok_buf, 0); set_view(p, tab, 1); set_view(p, tens, 2); set_view(p, ctx, 3); set_view(p, emb, 4); set_u32(p, tok_index, 5);
        for i in 0..10 { let b = shards.get(i).unwrap_or(&shards[0]); set_view(p, View::new(b), 6 + i); }
        set_view(p, ctx_out, 16); set_u32(p, emb_off, 17);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(1, 1), size(256, 1));
        Ok(())
    }

    /// PLE rows of a whole prefill chunk on the GPU: one threadgroup per token, ids in `tok_buf`, `c0`/`c1` = the two tokens before the chunk.
    #[allow(clippy::too_many_arguments)]
    pub fn ple_prefill(&mut self, p: &Pass, t: usize, tok_buf: View, tab: View, tens: View, emb: View, c0: i64, c1: i64, shards: &[Buffer]) -> Result<(), String> {
        assert!(shards.len() <= 10);
        let src = format!("#define GS 64\n#define DIL 3\n{}", self.s.misc);
        let pso = self.pso("ple_prefill", &src, "ple_prefill")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, tok_buf, 0); set_view(p, tab, 1); set_view(p, tens, 2); set_view(p, emb, 4);
        unsafe { p.enc.setBytes_length_atIndex(NonNull::new(&c0 as *const i64 as *mut _).unwrap(), 8, 3); p.enc.setBytes_length_atIndex(NonNull::new(&c1 as *const i64 as *mut _).unwrap(), 8, 5); }
        for i in 0..10 { let b = shards.get(i).unwrap_or(&shards[0]); set_view(p, View::new(b), 6 + i); }
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(t, 1), size(256, 1));
        Ok(())
    }

    pub fn mtp_fuse(&mut self, p: &Pass, t: usize, pe: View, ph: View, out: View) -> Result<(), String> {
        let src = format!("#define GS 64\n#define DIL 3\n{}", self.s.misc);
        let pso = self.pso("mtp_fuse", &src, "mtp_fuse")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, pe, 0); set_view(p, ph, 1); set_view(p, out, 2);
        p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(MTLSize { width: 2048, height: 4, depth: t }, MTLSize { width: 128, height: 1, depth: 1 });
        Ok(())
    }

    /// dst[0..n) = src[0..n) (32-bit words)
    pub fn copy_u32(&mut self, p: &Pass, n: usize, src: View, dst: View) -> Result<(), String> {
        let src_ = format!("#define GS 64\n#define DIL 3\n{}", self.s.misc);
        let pso = self.pso("copy_u32", &src_, "copy_u32")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, src, 0); set_view(p, dst, 1); set_u32(p, n as u32, 2);
        p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(n, 1), size(256, 1));
        Ok(())
    }

    // ---- GPU-resident speculative control ----
    fn misc_pso(&mut self, name: &str) -> Result<Pipeline, String> {
        let src = format!("#define GS 64\n#define DIL 3\n{}", self.s.misc);
        self.pso(name, &src, name)
    }
    pub fn spec_prep(&mut self, p: &Pass, state: View, ids: View) -> Result<(), String> {
        let pso = self.misc_pso("spec_prep")?; p.enc.setComputePipelineState(&pso); set_view(p, state, 0); set_view(p, ids, 1);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(1, 1), size(1, 1)); Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    pub fn spec_decide(&mut self, p: &Pass, tok: View, state: View, ctrl: View, ring: View, mtp_ids: View, ring_size: u32) -> Result<(), String> {
        let pso = self.misc_pso("spec_decide")?; p.enc.setComputePipelineState(&pso);
        set_view(p, tok, 0); set_view(p, state, 1); set_view(p, ctrl, 2); set_view(p, ring, 3); set_view(p, mtp_ids, 4); set_u32(p, ring_size, 5);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(1, 1), size(1, 1)); Ok(())
    }
    pub fn spec_finish(&mut self, p: &Pass, mtp_tok: View, state: View, ctrl: View) -> Result<(), String> {
        let pso = self.misc_pso("spec_finish")?; p.enc.setComputePipelineState(&pso); set_view(p, mtp_tok, 0); set_view(p, state, 1); set_view(p, ctrl, 2);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(1, 1), size(1, 1)); Ok(())
    }
    pub fn ple_ctx_select(&mut self, p: &Pass, mid: View, full: View, ctx: View, ctrl: View) -> Result<(), String> {
        let pso = self.misc_pso("ple_ctx_select")?; p.enc.setComputePipelineState(&pso); set_view(p, mid, 0); set_view(p, full, 1); set_view(p, ctx, 2); set_view(p, ctrl, 3);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(1, 1), size(1, 1)); Ok(())
    }
    /// dst[0..n) = src[0..n) only when ctrl[1] == 0 (previous speculation rejected).
    pub fn copy_u32_if_reject(&mut self, p: &Pass, n: usize, src: View, dst: View, ctrl: View) -> Result<(), String> {
        let pso = self.misc_pso("copy_u32_if_reject")?; p.enc.setComputePipelineState(&pso); set_view(p, src, 0); set_view(p, dst, 1); set_u32(p, n as u32, 2); set_view(p, ctrl, 3);
        p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(n, 1), size(256, 1)); Ok(())
    }

    /// a[i] += b[i] (bf16)
    pub fn add_bf16(&mut self, p: &Pass, n: usize, a: View, b: View) -> Result<(), String> {
        let src = format!("#define GS 64\n#define DIL 3\n{}", self.s.misc);
        let pso = self.pso("add_bf16", &src, "add_bf16")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, a, 0); set_view(p, b, 1); set_u32(p, n as u32, 2);
        p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(n, 1), size(256, 1));
        Ok(())
    }

    // ---- full attention ----
    #[allow(clippy::too_many_arguments)]
    pub fn attn_prep(&mut self, p: &Pass, t: usize, cap: usize, pos0: usize, qproj: View, kproj: View, vproj: View, qw: View, kw: View, qout: View, kc: View, vc: View) -> Result<(), String> {
        self.attn_prep_ex(p, t, cap, pos0, qproj, kproj, vproj, qw, kw, qout, kc, vc, None)
    }

    /// With `ctrl`, the write position / RoPE position is read from ctrl[0] on the GPU (speculative loop).
    #[allow(clippy::too_many_arguments)]
    pub fn attn_prep_ex(&mut self, p: &Pass, t: usize, cap: usize, pos0: usize, qproj: View, kproj: View, vproj: View, qw: View, kw: View, qout: View, kc: View, vc: View, ctrl: Option<View>) -> Result<(), String> {
        let src = format!("#define CTRL {}\n{}", ctrl.is_some() as u32, self.s.attn);
        let pso = self.pso(&format!("attn_prep_{}", ctrl.is_some()), &src, "attn_prep")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, qproj, 0); set_view(p, kproj, 1); set_view(p, vproj, 2); set_view(p, qw, 3); set_view(p, kw, 4);
        set_view(p, qout, 5); set_view(p, kc, 6); set_view(p, vc, 7);
        set_u32(p, cap as u32, 8); set_u32(p, pos0 as u32, 9); set_f32(p, 1.0e7f32.ln(), 10); set_f32(p, 1e-6, 11); set_u32(p, t as u32, 12);
        set_view(p, ctrl.unwrap_or(qproj), 13);
        self.bind_rope(p); p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(16 + 4, t), size(32, 1));
        Ok(())
    }

    pub fn attn_simple(&mut self, p: &Pass, t: usize, cap: usize, pos0: usize, q: View, kc: View, vc: View, out: View) -> Result<(), String> {
        let pso = self.pso("attn_simple", self.s.attn, "attn_simple")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, q, 0); set_view(p, kc, 1); set_view(p, vc, 2); set_view(p, out, 3);
        set_u32(p, cap as u32, 4); set_u32(p, pos0 as u32, 5); set_f32(p, 256f32.powf(-0.5), 6); set_u32(p, t as u32, 7);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(16, t), size(32, 1));
        Ok(())
    }

    /// Flash-decoding for one query token: `part` is fp32 scratch of NKV*nchunks*8*(256+2) floats, nchunks = ceil(len/128).
    pub fn attn_decode(&mut self, p: &Pass, len: usize, cap: usize, q: View, kc: View, vc: View, part: View, out: View) -> Result<(), String> {
        self.attn_decode_ex(p, len, cap, q, kc, vc, part, out, None, 256)
    }

    /// With `sel = (toks, ntoks)`: attend only to the token positions listed in `toks[0..ntoks[0])` (sparse indexer selection);
    /// `len` is then the maximum list length (fixes the grid).
    #[allow(clippy::too_many_arguments)]
    pub fn attn_decode_ex(&mut self, p: &Pass, len: usize, cap: usize, q: View, kc: View, vc: View, part: View, out: View, sel: Option<(View, View)>, q_stride: usize) -> Result<(), String> {
        self.attn_decode_partial_ex(p, len, cap, q, kc, vc, part, sel, q_stride)?;
        p.barrier(); // combine consumes the partials
        self.attn_decode_combine_ex(p, len, part, out)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attn_decode_partial_ex(&mut self, p: &Pass, len: usize, cap: usize, q: View, kc: View, vc: View, part: View, sel: Option<(View, View)>, q_stride: usize) -> Result<(), String> {
        let ch = attn_ch();
        let nchunks = len.div_ceil(ch);
        let v2 = sel.is_none() && std::env::var("BOZEN_ATTN_V2").is_ok(); // v2 (simdgroup-per-key) is slower; opt-in only
        let name = if v2 { "attn_decode_partial2" } else { "attn_decode_partial" };
        let src = format!("#define SEL {}\n#define CH {ch}\n{}", sel.is_some() as u32, self.s.attn);
        let pso = self.pso(&format!("{name}_{}_{ch}", sel.is_some()), &src, name)?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, q, 0); set_view(p, kc, 1); set_view(p, vc, 2); set_view(p, part, 3);
        set_u32(p, cap as u32, 4); set_u32(p, len as u32, 5); set_f32(p, 256f32.powf(-0.5), 6); set_u32(p, nchunks as u32, 7);
        let (tv, nv) = sel.unwrap_or((q, q));
        if !v2 { set_view(p, tv, 8); set_view(p, nv, 9); set_u32(p, q_stride as u32, 10); }
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(nchunks, 2), size(if v2 { 256 } else { ch }, 1));
        Ok(())
    }

    pub fn attn_decode_combine_ex(&mut self, p: &Pass, len: usize, part: View, out: View) -> Result<(), String> {
        let nchunks = len.div_ceil(attn_ch());
        let pso = self.pso("attn_decode_combine", self.s.attn, "attn_decode_combine")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, part, 0); set_view(p, out, 1); set_u32(p, nchunks as u32, 2);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(16, 1), size(256, 1));
        Ok(())
    }

    // ---- sparse indexer ----
    /// q heads: layernorm + rope -> qout[t][4][128]; raw key -> raw cache at pos0 + t (pos0 from ctrl[0] when given).
    #[allow(clippy::too_many_arguments)]
    pub fn idx_prep(&mut self, p: &Pass, t: usize, pos0: usize, qk: View, qw: View, qout: View, raw: View) -> Result<(), String> {
        self.idx_prep_ex(p, t, pos0, qk, qw, qout, raw, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn idx_prep_ex(&mut self, p: &Pass, t: usize, pos0: usize, qk: View, qw: View, qout: View, raw: View, ctrl: Option<View>) -> Result<(), String> {
        let src = format!("#define CTRL {}\n{}", ctrl.is_some() as u32, self.s.idx);
        let pso = self.pso(&format!("idx_prep_{}", ctrl.is_some()), &src, "idx_prep")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, qk, 0); set_view(p, qw, 1); set_view(p, qout, 2); set_view(p, raw, 3); set_u32(p, pos0 as u32, 4); set_f32(p, 1.0e7f32.ln(), 5); set_f32(p, 1e-6, 6);
        set_view(p, ctrl.unwrap_or(qk), 7);
        self.bind_rope(p); p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(5, t), size(32, 1));
        Ok(())
    }

    /// Speculative pair: pool the block (if any) closed by each of `rows` appended positions ctrl[0] + r.
    pub fn idx_pool_ctrl(&mut self, p: &Pass, rows: usize, raw: View, kw: View, pooled: View, ctrl: View) -> Result<(), String> {
        let pso = self.pso("idx_pool_ctrl", self.s.idx, "idx_pool_ctrl")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, raw, 0); set_view(p, kw, 1); set_view(p, pooled, 2); set_view(p, ctrl, 3); set_f32(p, 1.0e7f32.ln(), 4); set_f32(p, 1e-6, 5);
        self.bind_rope(p); p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(rows, 1), size(32, 1));
        Ok(())
    }

    /// Pool blocks b0 .. b0+n from the raw key cache into the pooled cache.
    pub fn idx_pool(&mut self, p: &Pass, b0: usize, n: usize, raw: View, kw: View, pooled: View) -> Result<(), String> {
        if n == 0 { return Ok(()); }
        let pso = self.pso("idx_pool", self.s.idx, "idx_pool")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, raw, 0); set_view(p, kw, 1); set_view(p, pooled, 2); set_u32(p, b0 as u32, 3); set_f32(p, 1.0e7f32.ln(), 4); set_f32(p, 1e-6, 5);
        self.bind_rope(p); p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(n, 1), size(32, 1));
        Ok(())
    }

    pub fn idx_scores(&mut self, p: &Pass, nb: usize, q: View, pooled: View, scores: View) -> Result<(), String> {
        self.idx_scores_ex(p, nb, q, pooled, scores, None, 0)
    }

    /// With `ctrl`: block count = (ctrl[0] + row + 1) / 4 (grid sized for `nb_max` blocks).
    #[allow(clippy::too_many_arguments)]
    pub fn idx_scores_ex(&mut self, p: &Pass, nb_max: usize, q: View, pooled: View, scores: View, ctrl: Option<View>, row: u32) -> Result<(), String> {
        let src = format!("#define CTRL {}\n{}", ctrl.is_some() as u32, self.s.idx);
        let pso = self.pso(&format!("idx_scores_{}", ctrl.is_some()), &src, "idx_scores")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, q, 0); set_view(p, pooled, 1); set_view(p, scores, 2); set_u32(p, nb_max as u32, 3); set_view(p, ctrl.unwrap_or(q), 4); set_u32(p, row, 5);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(nb_max.div_ceil(256).max(1), 1), size(256, 1));
        Ok(())
    }

    /// Top-512 block selection (requires nb > 512) expanded to a token list; `pos` = position of the decode token.
    pub fn idx_topk(&mut self, p: &Pass, nb: usize, pos: usize, scores: View, toks: View, ntoks: View) -> Result<(), String> {
        assert!(nb > 512);
        self.idx_topk_ex(p, nb, pos, scores, toks, ntoks, None, 0)
    }

    /// With `ctrl`: nb and pos derive from ctrl[0] + row; selects every visible token when nb <= 512 (dense regime).
    #[allow(clippy::too_many_arguments)]
    pub fn idx_topk_ex(&mut self, p: &Pass, nb: usize, pos: usize, scores: View, toks: View, ntoks: View, ctrl: Option<View>, row: u32) -> Result<(), String> {
        let src = format!("#define CTRL {}\n{}", ctrl.is_some() as u32, self.s.idx);
        let pso = self.pso(&format!("idx_topk_{}", ctrl.is_some()), &src, "idx_topk")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, scores, 0); set_view(p, toks, 1); set_view(p, ntoks, 2); set_u32(p, nb as u32, 3); set_u32(p, pos as u32, 4); set_view(p, ctrl.unwrap_or(scores), 5); set_u32(p, row, 6);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(1, 1), size(1024, 1));
        Ok(())
    }

    /// Causal flash attention (tensor units) for t > 1 tokens. q is head-major [16][t][256].
    #[allow(clippy::too_many_arguments)]
    pub fn attn_flash(&mut self, p: &Pass, t: usize, cap: usize, pos0: usize, q: View, kc: View, vc: View, out: View) -> Result<(), String> {
        let sg = 4;
        let src = format!("#define SG {sg}\n{}", self.s.flash);
        let pso = self.pso(&format!("attn_flash_{sg}"), &src, "attn_flash")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, q, 0); set_view(p, kc, 1); set_view(p, vc, 2); set_view(p, out, 3);
        set_u32(p, t as u32, 4); set_u32(p, cap as u32, 5); set_u32(p, pos0 as u32, 6); set_f32(p, 256f32.powf(-0.5), 7);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(t.div_ceil(64), 16), size(sg * 32, 1));
        Ok(())
    }

    // ---- sparse prefill (T queries per call) ----
    /// scores[row][b] for every query row and block b < (pos0+row+1)/4. `nb_max` = blocks visible to the last row; `ss` = row stride.
    #[allow(clippy::too_many_arguments)]
    pub fn idx_scores_pf(&mut self, p: &Pass, t: usize, pos0: usize, nb_max: usize, ss: usize, q: View, pooled: View, scores: View) -> Result<(), String> {
        if std::env::var("IDX_PF").map(|v| v != "mma").unwrap_or(false) == false {
            let pso = self.pso("idx_scores_pf_mma", self.s.idxmma, "idx_scores_pf_mma")?;
            p.enc.setComputePipelineState(&pso);
            set_view(p, q, 0); set_view(p, pooled, 1); set_view(p, scores, 2); set_u32(p, pos0 as u32, 3); set_u32(p, ss as u32, 4); set_u32(p, t as u32, 5); set_u32(p, nb_max as u32, 6);
            p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(nb_max.div_ceil(64).max(1), t.div_ceil(32)), size(32, 1));
            return Ok(());
        }
        let pso = self.pso("idx_scores_pf", self.s.idx, "idx_scores_pf")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, q, 0); set_view(p, pooled, 1); set_view(p, scores, 2); set_u32(p, pos0 as u32, 3); set_u32(p, ss as u32, 4);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(nb_max.div_ceil(256).max(1), t), size(256, 1));
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn idx_topk_pf(&mut self, p: &Pass, t: usize, pos0: usize, ss: usize, ts: usize, scores: View, toks: View, ntoks: View) -> Result<(), String> {
        let pso = self.pso("idx_topk_pf", self.s.idx, "idx_topk_pf")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, scores, 0); set_view(p, toks, 1); set_view(p, ntoks, 2); set_u32(p, pos0 as u32, 3); set_u32(p, ss as u32, 4); set_u32(p, ts as u32, 5);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(t, 1), size(1024, 1));
        Ok(())
    }

    /// Sparse attention of `t` verification rows on the tensor units; positions from ctrl[0] (+ row). toks: [t][ts].
    #[allow(clippy::too_many_arguments)]
    pub fn attn_sparse_ctrl(&mut self, p: &Pass, t: usize, cap: usize, ts: usize, q: View, kc: View, vc: View, toks: View, ntoks: View, out: View, ctrl: View, part: View, dense: bool) -> Result<(), String> {
        let sp = nax_splits(); let de = dense as u32;
        let pso = self.pso(&format!("attn_sparse_nax_ctrl_{sp}_{de}"), &format!("#define CTRL 1\n#define SPLITS {sp}\n#define DENSE {de}\n{}", self.s.spnax), "attn_sparse_pf")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, q, 0); set_view(p, kc, 1); set_view(p, vc, 2); set_view(p, toks, 3); set_view(p, ntoks, 4); set_view(p, out, 5);
        set_u32(p, cap as u32, 6); set_u32(p, t as u32, 7); set_u32(p, ts as u32, 8); set_f32(p, 256f32.powf(-0.5), 9); set_u32(p, 0, 10); set_u32(p, 0, 11); set_view(p, ctrl, 12); set_view(p, part, 13);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(MTLSize { width: t, height: 2, depth: sp }, size(64, 1));
        if sp > 1 { self.attn_sparse_combine(p, t, sp, part, out)?; }
        Ok(())
    }

    /// `attn_sparse_ctrl` without its combine step (batched decode: all sequences' partials in one level, then all combines).
    /// Returns the split count; when it is > 1 the caller must run `attn_sparse_combine_rows` after a barrier.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_sparse_ctrl_partial(&mut self, p: &Pass, t: usize, cap: usize, ts: usize, q: View, kc: View, vc: View, toks: View, ntoks: View, out: View, ctrl: View, part: View, dense: bool) -> Result<usize, String> {
        let sp = nax_splits(); let de = dense as u32;
        let pso = self.pso(&format!("attn_sparse_nax_ctrl_{sp}_{de}"), &format!("#define CTRL 1\n#define SPLITS {sp}\n#define DENSE {de}\n{}", self.s.spnax), "attn_sparse_pf")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, q, 0); set_view(p, kc, 1); set_view(p, vc, 2); set_view(p, toks, 3); set_view(p, ntoks, 4); set_view(p, out, 5);
        set_u32(p, cap as u32, 6); set_u32(p, t as u32, 7); set_u32(p, ts as u32, 8); set_f32(p, 256f32.powf(-0.5), 9); set_u32(p, 0, 10); set_u32(p, 0, 11); set_view(p, ctrl, 12); set_view(p, part, 13);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(MTLSize { width: t, height: 2, depth: sp }, size(64, 1));
        Ok(sp)
    }
    pub fn attn_sparse_splits(&self) -> usize { nax_splits() }
    /// Combine of `attn_sparse_ctrl_partial` (no barrier of its own).
    pub fn attn_sparse_combine_rows(&mut self, p: &Pass, t: usize, part: View, out: View) -> Result<(), String> {
        let sp = nax_splits();
        let pso = self.pso(&format!("attn_sparse_combine_{sp}"), &format!("#define SPLITS {sp}\n{}", self.s.spnax), "attn_sparse_combine")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, part, 0); set_view(p, out, 1);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(t * 16, 1), size(256, 1));
        Ok(())
    }

    fn attn_sparse_combine(&mut self, p: &Pass, t: usize, sp: usize, part: View, out: View) -> Result<(), String> {
        let pso = self.pso(&format!("attn_sparse_combine_{sp}"), &format!("#define SPLITS {sp}\n{}", self.s.spnax), "attn_sparse_combine")?;
        p.hw_barrier();
        p.enc.setComputePipelineState(&pso);
        set_view(p, part, 0); set_view(p, out, 1);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(t * 16, 1), size(256, 1));
        Ok(())
    }

    /// `n` query rows of a batch whose q tensor has `tq` rows (head stride), positions pos0.. (CPU-known); token lists [n][ts].
    #[allow(clippy::too_many_arguments)]
    pub fn attn_sparse_pf_rows(&mut self, p: &Pass, n: usize, tq: usize, pos0: usize, cap: usize, ts: usize, q: View, kc: View, vc: View, toks: View, ntoks: View, out: View, part: View, dense: bool) -> Result<(), String> {
        let sp = nax_splits(); let de = dense as u32;
        let pso = self.pso(&format!("attn_sparse_nax_rows_{sp}_{de}"), &format!("#define SPLITS {sp}\n#define DENSE {de}\n{}", self.s.spnax), "attn_sparse_pf")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, q, 0); set_view(p, kc, 1); set_view(p, vc, 2); set_view(p, toks, 3); set_view(p, ntoks, 4); set_view(p, out, 5);
        set_u32(p, cap as u32, 6); set_u32(p, tq as u32, 7); set_u32(p, ts as u32, 8); set_f32(p, 256f32.powf(-0.5), 9); set_u32(p, pos0 as u32, 10); set_u32(p, (pos0 + n) as u32, 11); set_view(p, q, 12); set_view(p, part, 13);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(MTLSize { width: n, height: 2, depth: sp }, size(64, 1));
        if sp > 1 { self.attn_sparse_combine(p, n, sp, part, out)?; }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attn_sparse_pf(&mut self, p: &Pass, t: usize, pos0: usize, cap: usize, ts: usize, q: View, kc: View, vc: View, toks: View, ntoks: View, out: View) -> Result<(), String> {
        let mode = std::env::var("ATTN_SP").unwrap_or_else(|_| "nax".into());
        if mode == "nax" {
            let pso = self.pso("attn_sparse_nax", self.s.spnax, "attn_sparse_pf")?;
            p.enc.setComputePipelineState(&pso);
            set_view(p, q, 0); set_view(p, kc, 1); set_view(p, vc, 2); set_view(p, toks, 3); set_view(p, ntoks, 4); set_view(p, out, 5);
            set_u32(p, cap as u32, 6); set_u32(p, t as u32, 7); set_u32(p, ts as u32, 8); set_f32(p, 256f32.powf(-0.5), 9); set_u32(p, pos0 as u32, 10); set_u32(p, (pos0 + t) as u32, 11); set_view(p, q, 12); set_view(p, out, 13);
            p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(t, 2), size(64, 1));
            return Ok(());
        }
        let scalar = mode != "mma";   // scalar kernel: reference path; the staged-tile variants (mma) are slower
        let (chk, sg) = (std::env::var("ATTN_SP_CHK").ok().and_then(|v| v.parse().ok()).unwrap_or(32usize), std::env::var("ATTN_SP_SG").ok().and_then(|v| v.parse().ok()).unwrap_or(4usize));
        let (src, name, nthr) = if scalar { (format!("#define SEL 1\n{}", self.s.attn), "attn_sparse_pf_scalar".to_string(), 128) }
                                else { (format!("#define CHK {chk}\n#define SG {sg}\n{}", self.s.spmma), format!("attn_sparse_pf_mma_{chk}_{sg}"), sg * 32) };
        let pso = self.pso(&name, &src, "attn_sparse_pf")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, q, 0); set_view(p, kc, 1); set_view(p, vc, 2); set_view(p, toks, 3); set_view(p, ntoks, 4); set_view(p, out, 5);
        set_u32(p, cap as u32, 6); set_u32(p, t as u32, 7); set_u32(p, ts as u32, 8); set_f32(p, 256f32.powf(-0.5), 9);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(t, 2), size(nthr, 1));
        Ok(())
    }

    /// Grouped sparse prefill attention: R neighbouring rows share one merged key list (each K/V row is read once per group).
    #[allow(clippy::too_many_arguments)]
    pub fn attn_sparse_pf_grouped(&mut self, p: &Pass, t: usize, cap: usize, ts: usize, r: usize, chk: usize, sg: usize,
                                  q: View, kc: View, vc: View, toks: View, ntoks: View, utoks: View, umask: View, un: View, qt: View, out: View) -> Result<(), String> {
        let mp = (r * 8).div_ceil(16) * 16;
        let qtg = if mp * 512 + chk * 512 <= 30000 { "#define QTG 1\n" } else { "" };
        let spd = std::env::var("SP_DEFS").unwrap_or_default();
        let qtg = format!("{qtg}{spd}\n");
        let defs = format!("{qtg}#define GROUPED 1\n#define R {r}\n#define MP {mp}\n#define CHK {chk}\n#define SG {sg}\n{}", self.s.spmma);
        let ngrp = t.div_ceil(r);
        let pso = self.pso(&format!("sp_qtile_{r}_{}", qtg.len()), &defs, "sp_qtile")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, q, 0); set_view(p, qt, 1); set_u32(p, t as u32, 2);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(ngrp, 2), size(256, 1));
        let sk = std::env::var("SP_SKIP").unwrap_or_default();
        if !sk.contains("union") {
        let pso = self.pso(&format!("sp_union_{r}_{}", qtg.len()), &defs, "sp_union")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, toks, 0); set_view(p, ntoks, 1); set_view(p, utoks, 2); set_view(p, umask, 3); set_view(p, un, 4); set_u32(p, t as u32, 5); set_u32(p, ts as u32, 6);
        p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(ngrp, 1), size(32, 1));
        }
        p.barrier();
        if sk.contains("attn") { return Ok(()); }
        let pso = self.pso(&format!("attn_sparse_pf_u_{r}_{chk}_{sg}_{}", qtg.len()), &defs, "attn_sparse_pf_u")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, qt, 0); set_view(p, kc, 1); set_view(p, vc, 2); set_view(p, utoks, 3); set_view(p, umask, 4); set_view(p, un, 5); set_view(p, out, 6);
        set_u32(p, cap as u32, 7); set_u32(p, t as u32, 8); set_u32(p, ts as u32, 9); set_f32(p, 256f32.powf(-0.5), 10);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(ngrp, 2), size(sg * 32, 1));
        Ok(())
    }

    pub fn attn_gate(&mut self, p: &Pass, t: usize, attn: View, qproj: View, out: View) -> Result<(), String> {
        let pso = self.pso("attn_gate", self.s.attn, "attn_gate")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, attn, 0); set_view(p, qproj, 1); set_view(p, out, 2);
        p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(16 * 256, t), size(256, 1));
        Ok(())
    }

    /// Build a prefetch plan from (buffer, offset, len) segments in consumption order; `chunk` bytes are issued per level barrier.
    pub fn prefetch_plan(&mut self, segs: Vec<(Buffer, usize, usize)>, chunk: usize) -> Result<PrefetchPlan, String> {
        let pso = self.pso("prefetch_read", &format!("#define GS 64\n#define DIL 3\n{}", self.s.misc), "prefetch_read")?;
        Ok(PrefetchPlan { pso, sink: self.sink()?, segs: segs.into_iter().collect(), chunk })
    }
    fn sink(&mut self) -> Result<Buffer, String> {
        if self.sink_buf.is_none() { self.sink_buf = Some(self.dev.alloc(16)?); }
        Ok(self.sink_buf.clone().unwrap())
    }

    // ---- fused hyper-connection (small t) ----
    /// epi 0: down projection (N=256) -> act = silu(d/4), also writes rms[t,4] (row 0); epi 1: injection head (N=4) -> injw.
    #[allow(clippy::too_many_arguments)]
    pub fn hc_norm_matvec(&mut self, p: &Pass, epi: u32, t: usize, x: View, nw: View, wt: &QWeight, out: View, rms: View) -> Result<(), String> {
        assert_eq!(wt.k, 8192);
        let nsg = 8;
        let src = format!("#define BITS {}\n#define GS {}\n#define EPI {epi}\n#define NSG {nsg}\n{}", wt.bits, wt.group_size, self.s.hcf);
        let pso = self.pso(&format!("hc_norm_matvec_{}_{}_{epi}", wt.bits, wt.group_size), &src, "hc_norm_matvec")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, x, 0); set_view(p, nw, 1); set_wview(p, wt, 2); set_view(p, wt.scales, 3); set_view(p, wt.biases, 4); set_view(p, out, 5); set_view(p, rms, 6);
        set_u32(p, wt.n as u32, 7); set_u32(p, (wt.w.offset as u32 & 3) * 8, 8); set_f32(p, 1e-6, 9);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(wt.n, t), size(nsg * 32, 1));
        Ok(())
    }

    /// up projection (K=256, N=4*2048) with the stream mix as epilogue.
    #[allow(clippy::too_many_arguments)]
    pub fn hc_up_mix(&mut self, p: &Pass, t: usize, act: View, x: View, nw: View, rms: View, up: &QWeight, mixed: View) -> Result<(), String> {
        assert!(up.k == 256 && up.n == 8192);
        let src = format!("#define BITS {}\n#define GS {}\n#define EPI 0\n#define NSG 8\n{}", up.bits, up.group_size, self.s.hcf);
        let pso = self.pso(&format!("hc_up_mix_{}_{}", up.bits, up.group_size), &src, "hc_up_mix")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, act, 0); set_view(p, x, 1); set_view(p, nw, 2); set_view(p, rms, 3); set_wview(p, up, 4); set_view(p, up.scales, 5); set_view(p, up.biases, 6);
        set_view(p, mixed, 7); set_u32(p, (up.w.offset as u32 & 3) * 8, 8);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(2048 / 4, t), size(128, 1));
        Ok(())
    }

    // ---- prefill MoE (tensor units) ----
    /// Sort (token,slot) pairs by expert and build the tile list. `bm` = rows per tile.
    pub fn moe_sort(&mut self, p: &Pass, pairs: usize, bm: usize, inds: View, sorted_pair: View, tiles: View, ntiles: View) -> Result<(), String> {
        let src = format!("#define BM {bm}\n#define BN 64\n#define BK 64\n#define SG 4\n#define MODE 0\n#define BITS 6\n#define GS 64\n#define BITS2 6\n#define GS2 64\n#define TOPK {}\n{}", MOE_TOPK, self.s.moep);
        let pso = self.pso(&format!("moe_sort_{bm}_{}", MOE_TOPK), &src, "moe_sort")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, inds, 0); set_view(p, sorted_pair, 1); set_view(p, tiles, 2); set_view(p, ntiles, 3); set_u32(p, pairs as u32, 4);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(1, 1), size(1024, 1));
        Ok(())
    }

    /// Expert GEMM over the sorted tile list. mode 0: gate+up (+SwiGLU) from `x` rows; mode 1: down projection scattered to pair rows.
    /// `w`/`w2` are expert-stacked ([E,n,k]); `max_tiles` bounds the grid (ceil(pairs/bm)+512).
    #[allow(clippy::too_many_arguments)]
    pub fn moe_gemm(&mut self, p: &Pass, mode: u32, bm: usize, bn: usize, bk: usize, sg: usize, max_tiles: usize, w: &QWeight, w2: Option<&QWeight>,
                    x: View, out: View, sorted_pair: View, tiles: View, ntiles: View) -> Result<(), String> {
        let (n, k) = (w.n, w.k);
        assert!(n % bn == 0 && k % bk == 0);
        let w2r = w2.unwrap_or(w);
        let extra = std::env::var("MOE_DEFS").unwrap_or_default();
        let src = format!("{extra}\n#define BM {bm}\n#define BN {bn}\n#define BK {bk}\n#define SG {sg}\n#define MODE {mode}\n#define BITS {}\n#define GS {}\n#define BITS2 {}\n#define GS2 {}\n#define TOPK {}\n{}",
                          w.bits, w.group_size, w2r.bits, w2r.group_size, MOE_TOPK, self.s.moep);
        let pso = self.pso(&format!("moe_gemm_{mode}_{bm}_{bn}_{bk}_{sg}_{}_{}_{}_{}_{extra}_{}", w.bits, w.group_size, w2r.bits, w2r.group_size, MOE_TOPK), &src, "moe_gemm")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, x, 0); set_wview(p, w, 1); set_view(p, w.scales, 2); set_view(p, w.biases, 3);
        set_wview(p, w2r, 4); set_view(p, w2r.scales, 5); set_view(p, w2r.biases, 6);
        set_view(p, out, 7); set_view(p, sorted_pair, 8); set_view(p, tiles, 9); set_view(p, ntiles, 10);
        set_u32(p, n as u32, 11); set_u32(p, k as u32, 12); set_u32(p, (w.w.offset as u32 & 3) * 8, 13); set_u32(p, (w2r.w.offset as u32 & 3) * 8, 14);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(n / bn, max_tiles), size(sg * 32, 1));
        Ok(())
    }

    /// Per-(row, 64-group) int8 activation quantization: q[m,k] int8, sa[m,g] = amax/127, ra[m,g] = code sums.
    pub fn act_quant(&mut self, p: &Pass, m: usize, k: usize, x: View, q: View, sa: View, ra: View) -> Result<(), String> {
        assert!(k % 64 == 0 && k / 8 <= 1024);
        let pso = self.pso("act_quant", &format!("#define MODE 0\n#define BM 64\n#define BN 64\n#define BK 64\n#define SG 4\n#define TOPK 8\n{}", self.s.moea8), "act_quant")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, x, 0); set_view(p, q, 1); set_view(p, sa, 2); set_view(p, ra, 3); set_u32(p, k as u32, 4);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(m, 1), size(k / 8, 1));
        Ok(())
    }

    /// A8 expert GEMM over the sorted tile list (6-bit, group 64 weights only).
    /// mode 0: gate+up+SwiGLU from token rows (`w2` = up); mode 1: down projection from the sorted int8 rows, scattered to pair rows.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_gemm_a8(&mut self, p: &Pass, mode: u32, bm: usize, bn: usize, sg: usize, max_tiles: usize, w: &QWeight, w2: Option<&QWeight>,
                       qa: View, sa: View, ra: View, out: View, sorted_pair: View, tiles: View, ntiles: View) -> Result<(), String> {
        let w2r = w2.unwrap_or(w);
        assert!(w.bits == 6 && w.group_size == 64 && w2r.bits == 6 && w2r.group_size == 64);
        let (n, k) = (w.n, w.k);
        assert!(n % bn == 0 && k % 64 == 0);
        let src = format!("#define MODE {mode}\n#define BM {bm}\n#define BN {bn}\n#define BK 64\n#define SG {sg}\n#define TOPK 8\n{}", self.s.moea8);
        let pso = self.pso(&format!("moe_gemm_a8_{mode}_{bm}_{bn}_{sg}"), &src, "moe_gemm_a8")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, qa, 0); set_view(p, sa, 1); set_view(p, ra, 2);
        set_wview(p, w, 3); set_view(p, w.scales, 4); set_view(p, w.biases, 5);
        set_wview(p, w2r, 6); set_view(p, w2r.scales, 7); set_view(p, w2r.biases, 8);
        set_view(p, out, 9); set_view(p, sorted_pair, 10); set_view(p, tiles, 11); set_view(p, ntiles, 12);
        set_u32(p, n as u32, 13); set_u32(p, k as u32, 14); set_u32(p, (w.w.offset as u32 & 3) * 8, 15); set_u32(p, (w2r.w.offset as u32 & 3) * 8, 16);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(n / bn, max_tiles), size(sg * 32, 1));
        Ok(())
    }

    /// Fragment-direct A8 expert GEMM (no threadgroup memory / barriers): 32-row tiles, 4 simdgroups x 16 columns per threadgroup. Same arguments
    /// and semantics as `moe_gemm_a8` with bm = 32, bn = 64 (tile list from `moe_sort` with bm = 32).
    #[allow(clippy::too_many_arguments)]
    pub fn moe_gemm_a8f(&mut self, p: &Pass, mode: u32, max_tiles: usize, w: &QWeight, w2: Option<&QWeight>, tm: View, tm2: Option<View>,
                        qa: View, sr: View, out: View, sorted_pair: View, tiles: View, ntiles: View) -> Result<(), String> {
        let w2r = w2.unwrap_or(w);
        assert!((w.bits == 6 || w.bits == 4) && w.group_size == 64 && w2r.bits == w.bits && w2r.group_size == 64);
        let (n, k) = (w.n, w.k);
        assert!(n % 64 == 0 && k % 64 == 0);
        let extra = std::env::var("A8F_DEFS").unwrap_or_default();
        let rb: usize = std::env::var("A8F_RB").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
        let wb = w.bits;
        let src = format!("{extra}\n#define MODE {mode}\n#define RB {rb}\n#define WB {wb}\n#define TOPK {}\n{}", MOE_TOPK, self.s.moea8f);
        let pso = self.pso(&format!("moe_gemm_a8f_{mode}_{rb}_{wb}_{extra}_{}", MOE_TOPK), &src, "moe_gemm_a8f")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, qa, 0); set_view(p, sr, 1); set_view(p, sr, 2);
        set_wview(p, w, 3); set_view(p, tm, 4); set_view(p, tm, 5);
        let tm2v = tm2.unwrap_or(tm);
        set_wview(p, w2r, 6); set_view(p, tm2v, 7); set_view(p, tm2v, 8);
        set_view(p, out, 9); set_view(p, sorted_pair, 10); set_view(p, tiles, 11); set_view(p, ntiles, 12);
        set_u32(p, n as u32, 13); set_u32(p, k as u32, 14); set_u32(p, (w.w.offset as u32 & 3) * 8, 15); set_u32(p, (w2r.w.offset as u32 & 3) * 8, 16);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(n / 64, max_tiles), size(128, 1));
        Ok(())
    }

    /// Build the transposed/interleaved (scale, bias) table [E][G][N][2] for an expert-stacked quantized weight (see `moe_gemm_a8f`).
    pub fn a8_meta_build(&mut self, w: &QWeight, experts: usize) -> Result<Buffer, String> {
        let (n, g) = (w.n, w.k / 64);
        let out = self.dev.alloc(experts * n * g * 2 * 2)?;
        let pso = self.pso("a8_meta_t", &format!("#define TOPK 8\n#define MODE 0\n#define RB 1\n{}", self.s.moea8f), "a8_meta_t")?;
        let p = self.begin()?;
        p.enc.setComputePipelineState(&pso);
        set_view(&p, w.scales, 0); set_view(&p, w.biases, 1); set_view(&p, View::new(&out), 2); set_u32(&p, n as u32, 3); set_u32(&p, g as u32, 4);
        p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(experts * n * g, 1), size(256, 1));
        p.finish()?;
        Ok(out)
    }

    /// Dense A8 fragment GEMM: y[m,n] (bf16) = x_q[m,:] . dequant(w[n,:]); `qa`/`sr` from `act_quant`; `tm` from `dense_a8_meta_build`.
    /// 6/8-bit weights, group size 64/128, n % 64 == 0, k % 64 == 0. `rb` = 32-row blocks per simdgroup (1 or 2).
    #[allow(clippy::too_many_arguments)]
    pub fn dense_a8f(&mut self, p: &Pass, rb: usize, w: &QWeight, tm: View, m: usize, qa: View, sr: View, y: View) -> Result<(), String> {
        let (n, k) = (w.n, w.k);
        assert!((w.bits == 4 || w.bits == 6 || w.bits == 8) && (w.group_size == 64 || w.group_size == 128) && n % 64 == 0 && k % 64 == 0);
        let src = format!("#define BITS {}\n#define GS {}\n#define RB {rb}\n{}", w.bits, w.group_size, self.s.densea8f);
        let pso = self.pso(&format!("dense_a8f_{}_{}_{rb}", w.bits, w.group_size), &src, "dense_a8f")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, qa, 0); set_view(p, sr, 1); set_wview(p, w, 2); set_view(p, tm, 3); set_view(p, y, 4);
        set_u32(p, m as u32, 5); set_u32(p, n as u32, 6); set_u32(p, k as u32, 7); set_u32(p, (w.w.offset as u32 & 3) * 8, 8);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(n / 64, m.div_ceil(32 * rb)), size(128, 1));
        Ok(())
    }

    /// Interleaved/transposed (scale, bias) table [G][N][2] for `dense_a8f`.
    pub fn dense_a8_meta_build(&mut self, w: &QWeight) -> Result<Buffer, String> {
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

    // ---- gated delta net ----
    pub fn gdn_gates(&mut self, p: &Pass, t: usize, hv: usize, a: View, b: View, a_log: View, dt_bias: View, g: View, beta: View) -> Result<(), String> {
        let pso = self.pso("gdn_gates", self.s.gdn, "gdn_gates")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, a, 0); set_view(p, b, 1); set_view(p, a_log, 2); set_view(p, dt_bias, 3); set_view(p, g, 4); set_view(p, beta, 5);
        set_u32(p, (t * hv) as u32, 6); set_u32(p, hv as u32, 7);
        p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(t * hv, 1), size(64, 1));
        Ok(())
    }

    /// Causal depthwise conv (k=4) + SiLU with 3-row state. `tc` = rows per thread chunk.
    pub fn gdn_conv(&mut self, p: &Pass, t: usize, c: usize, tc: usize, x: View, state_in: View, w: View, out: View, state_out: View, mid: Option<View>, nmid: usize) -> Result<(), String> {
        let pso = self.pso("gdn_conv", self.s.gdn, "gdn_conv")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, x, 0); set_view(p, state_in, 1); set_view(p, w, 2); set_view(p, out, 3); set_view(p, state_out, 4);
        set_u32(p, t as u32, 5); set_u32(p, c as u32, 6); set_u32(p, tc as u32, 7);
        set_view(p, mid.unwrap_or(state_out), 8); set_u32(p, if mid.is_some() { nmid as u32 } else { 0 }, 9);
        p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(c, t.div_ceil(tc)), size(128, 1));
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gdn_conv_norm(&mut self, p: &Pass, t: usize, c: usize, hk: usize, qscale: f32, x: View, state_in: View, w: View, out: View, state_out: View, mid: Option<View>, nmid: usize, qkn: View) -> Result<(), String> {
        let pso = self.pso("gdn_conv_norm", self.s.gdn, "gdn_conv_norm")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, x, 0); set_view(p, state_in, 1); set_view(p, w, 2); set_view(p, out, 3); set_view(p, state_out, 4);
        set_u32(p, t as u32, 5); set_u32(p, c as u32, 6);
        set_view(p, mid.unwrap_or(state_out), 7); set_u32(p, if mid.is_some() { nmid as u32 } else { 0 }, 8);
        set_view(p, qkn, 9); set_u32(p, hk as u32, 10); set_f32(p, qscale, 11);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(c / 128, 1), size(128, 1));
        Ok(())
    }

    pub fn gdn_qk_norm(&mut self, p: &Pass, t: usize, cin: usize, hk: usize, qscale: f32, conv: View, out: View) -> Result<(), String> {
        let pso = self.pso("gdn_qk_norm", self.s.gdn, "gdn_qk_norm")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, conv, 0); set_view(p, out, 1); set_u32(p, cin as u32, 2); set_u32(p, hk as u32, 3); set_f32(p, qscale, 4);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(2 * hk, t), size(32, 1));
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gdn_recurrent(&mut self, p: &Pass, t: usize, cin: usize, hk: usize, hv: usize, qkn: View, conv: View, g: View, beta: View, state: View, y: View, mid: Option<View>, nmid: usize) -> Result<(), String> {
        if t >= 64 && mid.is_none() && std::env::var("GDN_PIPE").map(|v| v != "0").unwrap_or(true) && hk == 16 && hv == 32 {
            let pso = self.pso("gdn_recurrent_pipe", self.s.gdnpipe, "gdn_recurrent_pipe")?;
            p.enc.setComputePipelineState(&pso);
            set_view(p, qkn, 0); set_view(p, conv, 1); set_view(p, g, 2); set_view(p, beta, 3); set_view(p, state, 4); set_view(p, y, 5);
            set_u32(p, t as u32, 6); set_u32(p, cin as u32, 7); set_u32(p, hk as u32, 8); set_u32(p, hv as u32, 9);
            p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(128 / 16, hv), size(128, 1));
            return Ok(());
        }
        let dvr = std::env::var("GDN_DVR").ok().and_then(|s| s.parse().ok()).unwrap_or(4usize);
        let src = format!("#define DVR {dvr}\n{}", self.s.gdn);
        let pso = self.pso(&format!("gdn_recurrent_{dvr}"), &src, "gdn_recurrent")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, qkn, 0); set_view(p, conv, 1); set_view(p, g, 2); set_view(p, beta, 3); set_view(p, state, 4); set_view(p, y, 5);
        set_u32(p, t as u32, 6); set_u32(p, cin as u32, 7); set_u32(p, hk as u32, 8); set_u32(p, hv as u32, 9);
        set_view(p, mid.unwrap_or(state), 10); set_u32(p, if mid.is_some() { nmid as u32 } else { 0 }, 11);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(128 / (4 * dvr), hv), size(128, 1));
        Ok(())
    }

    /// Speculative verification rows: outputs from the committed state (not written back); the rows' inputs go to the stash.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_recurrent_verify(&mut self, p: &Pass, t: usize, cin: usize, hk: usize, hv: usize, qkn: View, conv: View, g: View, beta: View, state: View, y: View,
                                sq: View, sc: View, sg: View, sb: View) -> Result<(), String> {
        let dvr = std::env::var("GDN_DVR").ok().and_then(|s| s.parse().ok()).unwrap_or(4usize);
        let pso = self.pso(&format!("gdn_recurrent_v_{dvr}"), &format!("#define DVR {dvr}\n#define GVERIFY 1\n{}", self.s.gdn), "gdn_recurrent")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, qkn, 0); set_view(p, conv, 1); set_view(p, g, 2); set_view(p, beta, 3); set_view(p, state, 4); set_view(p, y, 5);
        set_u32(p, t as u32, 6); set_u32(p, cin as u32, 7); set_u32(p, hk as u32, 8); set_u32(p, hv as u32, 9); set_view(p, state, 10); set_u32(p, 0, 11);
        set_view(p, sq, 12); set_view(p, sc, 13); set_view(p, sg, 14); set_view(p, sb, 15);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(128 / (4 * dvr), hv), size(128, 1));
        Ok(())
    }

    /// After the accept decision: apply stashed rows 0..=ctrl[1] to the committed state (same arithmetic as plain decoding).
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_commit(&mut self, p: &Pass, cin: usize, hk: usize, hv: usize, sq: View, sc: View, sg: View, sb: View, state: View, ctrl: View) -> Result<(), String> {
        let dvr = std::env::var("GDN_DVR").ok().and_then(|s| s.parse().ok()).unwrap_or(4usize);
        let pso = self.pso(&format!("gdn_recurrent_c_{dvr}"), &format!("#define DVR {dvr}\n#define GCOMMIT 1\n{}", self.s.gdn), "gdn_recurrent")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, sq, 0); set_view(p, sc, 1); set_view(p, sg, 2); set_view(p, sb, 3); set_view(p, state, 4); set_view(p, state, 5);
        set_u32(p, 0, 6); set_u32(p, cin as u32, 7); set_u32(p, hk as u32, 8); set_u32(p, hv as u32, 9); set_view(p, state, 10); set_u32(p, 0, 11); set_view(p, ctrl, 16);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(128 / (4 * dvr), hv), size(128, 1));
        Ok(())
    }

    pub fn gdn_norm_gate(&mut self, p: &Pass, t: usize, hv: usize, eps: f32, y: View, z: View, w: View, out: View) -> Result<(), String> {
        let pso = self.pso("gdn_norm_gate", self.s.gdn, "gdn_norm_gate")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, y, 0); set_view(p, z, 1); set_view(p, w, 2); set_view(p, out, 3); set_u32(p, hv as u32, 4); set_f32(p, eps, 5);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(hv, t), size(32, 1));
        Ok(())
    }

    /// Dispatch-overhead probe: `n` tiny dependent dispatches (grid of `threads`).
    pub fn bench_chain(&mut self, p: &Pass, threads: usize, buf: View) -> Result<(), String> {
        let src = format!("#define ROWW 1024\n{}", self.s.bench);
        let pso = self.pso("bench_chain", &src, "bench_chain")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, buf, 0);
        p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(threads, 1), size(threads.min(256), 1));
        Ok(())
    }

    /// Debug: dump the cooperative-tensor element layout (col,row per thread/element) of a BMxBN int32 matmul2d.
    pub fn coop_layout(&mut self, p: &Pass, bm: usize, bn: usize, sg: usize, out: View) -> Result<(), String> {
        let src = format!("#define COOP_LAYOUT\n#define BM {bm}\n#define BN {bn}\n#define SG {sg}\n{}", self.s.bench);
        let pso = self.pso(&format!("coop_layout_{bm}_{bn}_{sg}"), &src, "coop_layout")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, out, 0);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(1, 1), size(sg * 32, 1));
        Ok(())
    }

    /// Debug: element->(dim0,dim1) layout of the left/right input and destination cooperative tensors of a bf16 MxNxK matmul2d (1 simdgroup).
    pub fn coop_in_layout(&mut self, p: &Pass, mm: usize, nn: usize, kk: usize, out: View) -> Result<(), String> {
        let bt = if std::env::var("COOP_BT").map(|v| v == "0").unwrap_or(false) { "false" } else { "true" };
        let src = format!("#define COOP_IN_LAYOUT\n#define BT {bt}\n#define MM {mm}\n#define NN {nn}\n#define KK {kk}\n{}", self.s.bench);
        let pso = self.pso(&format!("coop_in_layout_{mm}_{nn}_{kk}_{bt}"), &src, "coop_in_layout")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, out, 0);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(1, 1), size(32, 1));
        Ok(())
    }

    /// Debug: int8 matmul2d operand/destination cooperative layouts for an MxNxK single-simdgroup op.
    pub fn coop_i8_layout(&mut self, p: &Pass, mm: usize, nn: usize, kk: usize, out: View) -> Result<(), String> {
        let src = format!("#define COOP_I8_LAYOUT\n#define MM {mm}\n#define NN {nn}\n#define KK {kk}\n{}", self.s.bench);
        let pso = self.pso(&format!("coop_i8_layout_{mm}_{nn}_{kk}"), &src, "coop_i8_layout")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, out, 0);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(1, 1), size(32, 1));
        Ok(())
    }

    /// Dense int8 GEMM through Metal 4 tensor ops (int8 x int8 -> int32), bench only: C[m,n] = A[m,:] . B[n,:]
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_i8(&mut self, p: &Pass, bm: usize, bn: usize, sg: usize, m: usize, n: usize, k: usize, a: View, b: View, c: View) -> Result<(), String> {
        let src = format!("#define GEMM_I8\n#define BM {bm}\n#define BN {bn}\n#define SG {sg}\n{}", self.s.bench);
        let pso = self.pso(&format!("gemm_i8_{bm}_{bn}_{sg}"), &src, "gemm_i8")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, a, 0); set_view(p, b, 1); set_view(p, c, 2); set_u32(p, m as u32, 3); set_u32(p, n as u32, 4); set_u32(p, k as u32, 5);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(n.div_ceil(bn), m.div_ceil(bm)), size(sg * 32, 1));
        Ok(())
    }

    /// Alternative read patterns for the bandwidth probe. kind 0 = per-thread contiguous chunk (CH x 16B), 1 = simdgroup-row u32.
    pub fn bench_read_kind(&mut self, p: &Pass, kind: usize, bytes: usize, param: usize, buf: View, out: View) -> Result<(), String> {
        let (func, defs, grid, tg) = match kind {
            0 => ("bench_read_rows", format!("#define CH {param}\n#define ROWW 1024\n"), bytes / (param * 16), 128usize),
            _ => ("bench_read_u32", format!("#define ROWW {param}\n#define CH 8\n"), bytes / (param * 4) * 32, 256usize),
        };
        let src = format!("{defs}{}", self.s.bench);
        let pso = self.pso(&format!("{func}_{param}"), &src, func)?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, buf, 0); set_view(p, out, 1); set_u32(p, (bytes / 16) as u32, 2);
        p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(grid, 1), size(tg, 1));
        Ok(())
    }
}

#[derive(Clone, Copy, Debug)]
pub struct QGemmCfg { pub bm: usize, pub bn: usize, pub bk: usize, pub sg: usize }
