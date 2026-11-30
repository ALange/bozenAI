//! Qwen3.5 gated-delta-net layer (48 of the 64 decoder layers).
use super::*;
use kernels::qwen35::Kernels;
use kernels::{Pass, QWeight, View};
use metal_rt::{Buffer, Device};

pub struct GdnWeights<'a> {
    pub qkv: QWeight<'a>, pub z: QWeight<'a>, pub b: QWeight<'a>, pub a: QWeight<'a>, pub out: QWeight<'a>,
    pub conv_w: View<'a>, pub a_log: View<'a>, pub dt_bias: View<'a>, pub norm_w: View<'a>,
}

impl<'a> GdnWeights<'a> {
    pub fn load(st: &'a Store, pre: &str) -> Result<Self, String> {
        let p = format!("{pre}.linear_attn");
        Ok(Self { qkv: st.qweight(&format!("{p}.in_proj_qkv"))?, z: st.qweight(&format!("{p}.in_proj_z"))?,
                  b: st.qweight(&format!("{p}.in_proj_b"))?, a: st.qweight(&format!("{p}.in_proj_a"))?,
                  out: st.qweight(&format!("{p}.out_proj"))?, conv_w: st.view(&format!("{p}.conv1d.weight"))?,
                  a_log: st.view(&format!("{p}.A_log"))?, dt_bias: st.view(&format!("{p}.dt_bias"))?, norm_w: st.view(&format!("{p}.norm.weight"))? })
    }
}

/// Per-sequence state: 3-row conv window (ping-pong) + fp32 recurrent state [HV, DK, DK].
/// With `save_mid` set, the kernels also snapshot rec/conv after each of the first `nmid` rows of the next call, which is how
/// a speculative round rolls the state back to the last accepted row.
pub struct GdnState { pub conv: [Buffer; 2], pub rec: Buffer, pub cur: usize,
                     pub rec_mid: Buffer, pub conv_mid: Buffer, pub save_mid: bool, pub nmid: usize }
/// Rows of mid-state that can be saved (a verify round has at most 5 rows: 4 rejectable).
pub const MID: usize = 4;
impl GdnState {
    pub fn new(dev: &Device) -> Result<Self, String> {
        let s = Self { conv: [dev.alloc(3 * CONV_DIM * 2)?, dev.alloc(3 * CONV_DIM * 2)?], rec: dev.alloc(HV * DK * DK * 4)?, cur: 0,
                       rec_mid: dev.alloc(MID * HV * DK * DK * 4)?, conv_mid: dev.alloc(MID * 3 * CONV_DIM * 2)?, save_mid: false, nmid: 1 };
        s.reset();
        Ok(s)
    }
    pub fn reset(&self) {
        for b in &self.conv { unsafe { std::ptr::write_bytes(metal_rt::contents_ptr(b), 0, 3 * CONV_DIM * 2) } }
        unsafe { std::ptr::write_bytes(metal_rt::contents_ptr(&self.rec), 0, HV * DK * DK * 4) }
    }
    /// State after row `row` of the last saved round (row 0 = after the first row).
    pub fn rec_at(&self, row: usize) -> View<'_> { View { buf: &self.rec_mid, offset: row.min(MID - 1) * HV * DK * DK * 4 } }
    pub fn conv_at(&self, row: usize) -> View<'_> { View { buf: &self.conv_mid, offset: row.min(MID - 1) * 3 * CONV_DIM * 2 } }
}

pub struct GdnScratch { pub mixed: Buffer, pub z: Buffer, pub a: Buffer, pub b: Buffer, pub g: Buffer, pub beta: Buffer,
                        pub conv_out: Buffer, pub qkn: Buffer, pub y: Buffer, pub normed: Buffer }
impl GdnScratch {
    pub fn new(dev: &Device, max_t: usize) -> Result<Self, String> {
        Ok(Self { mixed: dev.alloc(max_t * CONV_DIM * 2)?, z: dev.alloc(max_t * VAL_DIM * 2)?,
                  a: dev.alloc(max_t * HV * 2)?, b: dev.alloc(max_t * HV * 2)?, g: dev.alloc(max_t * HV * 4)?, beta: dev.alloc(max_t * HV * 4)?,
                  conv_out: dev.alloc(max_t * CONV_DIM * 2)?, qkn: dev.alloc(max_t * 2 * KEY_DIM * 2)?,
                  y: dev.alloc(max_t * VAL_DIM * 2)?, normed: dev.alloc(max_t * VAL_DIM * 2)? })
    }
}

impl GdnWeights<'_> {
    /// x: [t, H] bf16 (already normed). out: [t, H]. Advances `st`.
    pub fn forward(&self, k: &mut Kernels, p: &Pass, t: usize, x: View, sc: &GdnScratch, st: &mut GdnState, out: View) -> Result<(), String> {
        // verify rows: qkv + z in one packed dispatch (Kernels::pack_verify)
        if !(qvnax_route(&self.qkv, t) && k.qvnax_group(p, &[self.qkv, self.z], false, t, x, &[v(&sc.mixed), v(&sc.z)])?) {
            linear(k, p, &self.qkv, t, x, v(&sc.mixed))?;
            linear(k, p, &self.z, t, x, v(&sc.z))?;
        }
        // b/a (N = 48, cache-resident): one dispatch below the GEMM size (qmv2 = the per-row matvec for both)
        if t >= GEMM_MIN_T { linear(k, p, &self.b, t, x, v(&sc.b))?; linear(k, p, &self.a, t, x, v(&sc.a))?; }
        else { k.qmv2(p, &self.b, &self.a, t, x, v(&sc.b), v(&sc.a))?; }
        k.gdn_gates(p, t, HV, v(&sc.a), v(&sc.b), self.a_log, self.dt_bias, v(&sc.g), v(&sc.beta))?;
        let (cin, cout) = (st.cur, 1 - st.cur);
        let mid = st.save_mid.then_some(st.nmid);
        let conv_mid = st.save_mid.then(|| (v(&st.conv_mid), st.nmid));
        k.gdn_conv(p, t, CONV_DIM, 64, v(&sc.mixed), v(&st.conv[cin]), self.conv_w, v(&sc.conv_out), v(&st.conv[cout]), conv_mid)?;
        st.cur = cout;
        k.gdn_qk_norm(p, t, CONV_DIM, HK, (DK as f32).powf(-0.5), v(&sc.conv_out), v(&sc.qkn))?;
        let rec_mid = mid.map(|n| (v(&st.rec_mid), n));
        k.gdn_recurrent(p, t, CONV_DIM, HK, HV, v(&sc.qkn), v(&sc.conv_out), v(&sc.g), v(&sc.beta), v(&st.rec), v(&sc.y), rec_mid)?;
        k.gdn_norm_gate(p, t, HV, EPS, v(&sc.y), v(&sc.z), self.norm_w, v(&sc.normed))?;
        linear(k, p, &self.out, t, v(&sc.normed), out)?;
        Ok(())
    }
}
