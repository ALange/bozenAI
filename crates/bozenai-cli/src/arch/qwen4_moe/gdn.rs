//! Gated-delta-net layer: composition of kernels (will move into the model crate).
use kernels::qwen4_moe::{Kernels, QGemmCfg};
use kernels::{Pass, QWeight, View};
use metal_rt::{Buffer, Device};

pub const HK: usize = 16;
pub const HV: usize = 32;
pub const DK: usize = 128;
pub const KEY_DIM: usize = HK * DK;          // 2048
pub const VAL_DIM: usize = HV * DK;          // 4096
pub const CONV_DIM: usize = 2 * KEY_DIM + VAL_DIM; // 8192

/// Weights of GDN layer `layer` (checkpoint layout of the MLX conversions).
pub fn load<'a>(st: &'a crate::Store, layer: usize) -> Result<GdnWeights<'a>, String> {
    let pre = format!("language_model.model.layers.{layer}.linear_attn");
    Ok(GdnWeights {
        qkv: st.qweight(&format!("{pre}.in_proj_qkv"))?, z: st.qweight(&format!("{pre}.in_proj_z"))?,
        b: st.qweight(&format!("{pre}.in_proj_b"))?, a: st.qweight(&format!("{pre}.in_proj_a"))?, out: st.qweight(&format!("{pre}.out_proj"))?,
        conv_w: st.view(&format!("{pre}.conv1d.weight"))?, a_log: st.view(&format!("{pre}.A_log"))?,
        dt_bias: st.view(&format!("{pre}.dt_bias"))?, norm_w: st.view(&format!("{pre}.norm.weight"))?,
    })
}

pub const PAD: usize = 256; // activation row padding required by the tensor-op GEMM tile height

/// Quantized linear: tensor-unit GEMM for prefill-sized batches, split-K matvec otherwise.
pub fn linear(k: &mut Kernels, p: &Pass, w: &QWeight, t: usize, x: View, y: View) -> Result<(), String> {
    // the concurrency kernel set switches to the tensor-unit GEMM at a lower row count (batched decode rows)
    let gemm_min = if k.is_batch() { batch_gemm_min() } else { 32 };
    if t >= gemm_min {
        let bk = if w.k % 128 == 0 { 128 } else if w.k % 64 == 0 { 64 } else { 0 };
        if bk > 0 {
            // small N or small K: BM=256 leaves most of the 80 cores idle (N=256 -> 32 threadgroups) -> use 128-row tiles
            if let (true, Ok(c)) = (w.n >= 1024, std::env::var("QG_CFG")) {   // tuning experiments: QG_CFG=bm,bn,bk,sg
                let v: Vec<usize> = c.split(',').filter_map(|x| x.parse().ok()).collect();
                if v.len() == 4 && w.n % v[1] == 0 && w.k % v[2] == 0 { return k.qgemm(p, QGemmCfg { bm: v[0], bn: v[1], bk: v[2], sg: v[3] }, w, t, x, y); }
            }
            if w.n % 64 == 0 {
                let bm = if w.n <= 512 || w.k <= 512 { 128 } else { 256 };
                let (bm, sg) = if w.n == 256 { (std::env::var("QG_DOWN_BM").ok().and_then(|v| v.parse().ok()).unwrap_or(bm), std::env::var("QG_DOWN_SG").ok().and_then(|v| v.parse().ok()).unwrap_or(8)) } else { (bm, 8) };
                return k.qgemm(p, QGemmCfg { bm, bn: 64, bk, sg }, w, t, x, y);
            }
            if w.n % 48 == 0 { return k.qgemm(p, QGemmCfg { bm: 32, bn: 48, bk, sg: 2 }, w, t, x, y); }
            // N = 32 (GDN b / a projections: 32 value heads): a 32-column tile; the matvec fallback is ~30x slower for a prefill batch
            if w.n % 32 == 0 { return k.qgemm(p, QGemmCfg { bm: std::env::var("QG_N32_BM").ok().and_then(|v| v.parse().ok()).unwrap_or(32), bn: 32, bk, sg: 2 }, w, t, x, y); }
        }
    }
    k.qmv(p, w, t, x, y)
}

/// Rows from which batched decode uses the GEMM (`BATCH_GEMM_MIN`; default 33 = never for <= 32-row batches: the GEMM measured
/// 1.5x slower than multi-row matvecs at 9..32 rows).
pub fn batch_gemm_min() -> usize { static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new(); *V.get_or_init(|| std::env::var("BATCH_GEMM_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(33)) }

pub struct GdnWeights<'a> {
    pub qkv: QWeight<'a>, pub z: QWeight<'a>, pub b: QWeight<'a>, pub a: QWeight<'a>, pub out: QWeight<'a>,
    pub conv_w: View<'a>, pub a_log: View<'a>, pub dt_bias: View<'a>, pub norm_w: View<'a>,
}

/// Per-sequence state of one GDN layer: 3-row conv window (ping-pong) + fp32 recurrent state.
/// Max per-row state snapshots kept for speculative rollback (verify rows - 1).
pub const MAX_MID: usize = 3;
pub struct GdnState { pub conv: [Buffer; 2], pub rec: Buffer, pub cur: usize, pub rec_mid: Buffer, pub conv_mid: Buffer, pub save_mid: bool, pub nmid: usize,
                     /// deferred speculative commit: stashed verification-row inputs (qkn / conv / g / beta layouts, 4 rows); `defer` selects the mode
                     pub st_qkn: Buffer, pub st_conv: Buffer, pub st_g: Buffer, pub st_beta: Buffer, pub defer: bool }
impl GdnState {
    pub fn new(dev: &Device) -> Result<Self, String> {
        let s = Self { conv: [dev.alloc(3 * CONV_DIM * 2)?, dev.alloc(3 * CONV_DIM * 2)?], rec: dev.alloc(HV * DK * DK * 4)?, cur: 0, rec_mid: dev.alloc(MAX_MID * HV * DK * DK * 4)?, conv_mid: dev.alloc(MAX_MID * 3 * CONV_DIM * 2)?, save_mid: false, nmid: 1,
                      st_qkn: dev.alloc(4 * 2 * HK * DK * 2)?, st_conv: dev.alloc(4 * CONV_DIM * 2)?, st_g: dev.alloc(4 * HV * 4)?, st_beta: dev.alloc(4 * HV * 4)?, defer: false };
        s.reset();
        Ok(s)
    }
    pub fn reset(&self) {
        for b in &self.conv { unsafe { std::ptr::write_bytes(metal_rt::contents_ptr(b), 0, 3 * CONV_DIM * 2) } }
        unsafe { std::ptr::write_bytes(metal_rt::contents_ptr(&self.rec), 0, HV * DK * DK * 4) }
    }
}

/// Scratch for up to `max_t` tokens (rows padded for the GEMM tile).
pub struct GdnScratch { pub mixed: Buffer, pub z: Buffer, pub a: Buffer, pub b: Buffer, pub g: Buffer, pub beta: Buffer,
                        pub conv_out: Buffer, pub qkn: Buffer, pub y: Buffer, pub normed: Buffer }
impl GdnScratch {
    pub fn new(dev: &Device, max_t: usize) -> Result<Self, String> {
        let r = max_t.div_ceil(PAD) * PAD;
        Ok(Self { mixed: dev.alloc(r * CONV_DIM * 2)?, z: dev.alloc(r * VAL_DIM * 2)?, a: dev.alloc(r * HV * 2)?, b: dev.alloc(r * HV * 2)?,
                  g: dev.alloc(r * HV * 4)?, beta: dev.alloc(r * HV * 4)?, conv_out: dev.alloc(r * CONV_DIM * 2)?,
                  qkn: dev.alloc(r * 2 * KEY_DIM * 2)?, y: dev.alloc(r * VAL_DIM * 2)?, normed: dev.alloc(r * VAL_DIM * 2)? })
    }
}

fn v(b: &Buffer) -> View<'_> { View::new(b) }

impl GdnWeights<'_> {
    /// x: [t, 2048] bf16 (already mixed/normed input). out: [t, 2048]. Advances `st` (conv window ping-pong + recurrent state).
    /// Levels: 4 projections | gates + conv | qk norm | recurrence | norm*gate | out proj.
    pub fn forward(&self, k: &mut Kernels, p: &Pass, t: usize, x: View, sc: &GdnScratch, st: &mut GdnState, out: View) -> Result<(), String> {
        p.concurrent("gdn");
        // prefill: the z projection runs concurrently with the (latency-bound) recurrence instead of with the qkv projection
        let z_late = t > 8 && std::env::var("GDN_Z_EARLY").is_err();
        linear(k, p, &self.qkv, t, x, v(&sc.mixed))?;
        if !z_late { linear(k, p, &self.z, t, x, v(&sc.z))?; }
        linear(k, p, &self.b, t, x, v(&sc.b))?;
        linear(k, p, &self.a, t, x, v(&sc.a))?;
        p.barrier();
        k.gdn_gates(p, t, HV, v(&sc.a), v(&sc.b), self.a_log, self.dt_bias, v(&sc.g), v(&sc.beta))?;
        let (cin, cout) = (st.cur, 1 - st.cur);
        if t <= 8 && std::env::var("BOZEN_NO_CONVNORM").is_err() {
            // decode / verification: conv + SiLU + q/k norm in one kernel (one level less per layer)
            k.gdn_conv_norm(p, t, CONV_DIM, HK, (DK as f32).powf(-0.5), v(&sc.mixed), v(&st.conv[cin]), self.conv_w, v(&sc.conv_out), v(&st.conv[cout]), if st.save_mid { Some(v(&st.conv_mid)) } else { None }, st.nmid, v(&sc.qkn))?;
            st.cur = cout;
            p.barrier();
        } else {
            k.gdn_conv(p, t, CONV_DIM, 64, v(&sc.mixed), v(&st.conv[cin]), self.conv_w, v(&sc.conv_out), v(&st.conv[cout]), if st.save_mid { Some(v(&st.conv_mid)) } else { None }, st.nmid)?;
            st.cur = cout;
            p.barrier();
            k.gdn_qk_norm(p, t, CONV_DIM, HK, (DK as f32).powf(-0.5), v(&sc.conv_out), v(&sc.qkn))?;
            p.barrier();
        }
        if st.save_mid && st.defer {
            k.gdn_recurrent_verify(p, t, CONV_DIM, HK, HV, v(&sc.qkn), v(&sc.conv_out), v(&sc.g), v(&sc.beta), v(&st.rec), v(&sc.y), v(&st.st_qkn), v(&st.st_conv), v(&st.st_g), v(&st.st_beta))?;
        } else {
            k.gdn_recurrent(p, t, CONV_DIM, HK, HV, v(&sc.qkn), v(&sc.conv_out), v(&sc.g), v(&sc.beta), v(&st.rec), v(&sc.y), if st.save_mid { Some(v(&st.rec_mid)) } else { None }, st.nmid)?;
        }
        if z_late { linear(k, p, &self.z, t, x, v(&sc.z))?; }
        p.barrier();
        k.gdn_norm_gate(p, t, HV, 1e-6, v(&sc.y), v(&sc.z), self.norm_w, v(&sc.normed))?;
        p.barrier();
        linear(k, p, &self.out, t, v(&sc.normed), out)?;
        p.barrier();
        p.set_auto_barrier(true);
        Ok(())
    }
}

impl GdnWeights<'_> {
    /// Prefill path (t > 8, no snapshots) with one timed pass per sub-stage (profiling only).
    pub fn forward_timed(&self, k: &mut Kernels, t: usize, x: View, sc: &GdnScratch, st: &mut GdnState, out: View, acc: &mut std::collections::BTreeMap<String, f64>) -> Result<(), String> {
        let mut tm = |k: &mut Kernels, name: &str, f: &mut dyn FnMut(&mut Kernels, &Pass) -> Result<(), String>| -> Result<(), String> {
            let p = k.begin()?; f(k, &p)?; *acc.entry(format!("gdn: {name}")).or_default() += p.finish_timed()?; Ok(()) };
        tm(k, "qkv proj", &mut |k, p| linear(k, p, &self.qkv, t, x, v(&sc.mixed)))?;
        tm(k, "z proj", &mut |k, p| linear(k, p, &self.z, t, x, v(&sc.z)))?;
        tm(k, "b+a proj", &mut |k, p| { linear(k, p, &self.b, t, x, v(&sc.b))?; linear(k, p, &self.a, t, x, v(&sc.a)) })?;
        tm(k, "gates", &mut |k, p| k.gdn_gates(p, t, HV, v(&sc.a), v(&sc.b), self.a_log, self.dt_bias, v(&sc.g), v(&sc.beta)))?;
        let (cin, cout) = (st.cur, 1 - st.cur);
        tm(k, "conv", &mut |k, p| k.gdn_conv(p, t, CONV_DIM, 64, v(&sc.mixed), v(&st.conv[cin]), self.conv_w, v(&sc.conv_out), v(&st.conv[cout]), None, 0))?;
        st.cur = cout;
        tm(k, "qk norm", &mut |k, p| k.gdn_qk_norm(p, t, CONV_DIM, HK, (DK as f32).powf(-0.5), v(&sc.conv_out), v(&sc.qkn)))?;
        tm(k, "recurrence", &mut |k, p| k.gdn_recurrent(p, t, CONV_DIM, HK, HV, v(&sc.qkn), v(&sc.conv_out), v(&sc.g), v(&sc.beta), v(&st.rec), v(&sc.y), None, 0))?;
        tm(k, "norm*gate", &mut |k, p| k.gdn_norm_gate(p, t, HV, 1e-6, v(&sc.y), v(&sc.z), self.norm_w, v(&sc.normed)))?;
        tm(k, "out proj", &mut |k, p| linear(k, p, &self.out, t, v(&sc.normed), out))?;
        Ok(())
    }
}
