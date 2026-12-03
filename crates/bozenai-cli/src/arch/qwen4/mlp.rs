//! Dense SwiGLU MLP of a Qwen4 layer: down(silu(gate(x)) * up(x)).
use super::dims::dims;
use super::gdn::{linear, PAD};
use crate::Store;
use kernels::qwen4::Kernels;
use kernels::{Pass, QWeight, View};
use metal_rt::{Buffer, Device};

pub struct MlpWeights<'a> { pub gate: QWeight<'a>, pub up: QWeight<'a>, pub down: QWeight<'a> }
impl<'a> MlpWeights<'a> {
    pub fn load(st: &'a Store, pre: &str) -> Result<Self, String> {
        let w = Self { gate: st.qweight(&format!("{pre}.gate_proj"))?, up: st.qweight(&format!("{pre}.up_proj"))?, down: st.qweight(&format!("{pre}.down_proj"))? };
        let inter = dims().inter;
        if w.gate.n != inter || w.up.n != inter || w.down.k != inter { return Err(format!("{pre}: MLP width {}x{} does not match intermediate_size {inter}", w.gate.n, w.down.k)); }
        Ok(w)
    }
}

/// Scratch for up to `max_t` rows: gate and up projections (the SwiGLU result overwrites `gate`).
pub struct MlpScratch { pub gate: Buffer, pub up: Buffer, pub act: Buffer }
impl MlpScratch {
    pub fn new(dev: &Device, max_t: usize) -> Result<Self, String> {
        let r = max_t.div_ceil(PAD) * PAD; let i = dims().inter;
        Ok(Self { gate: dev.alloc(r * i * 2)?, up: dev.alloc(r * i * 2)?, act: dev.alloc(r * i * 2)? })
    }
}
fn v(b: &Buffer) -> View<'_> { View::new(b) }

impl MlpWeights<'_> {
    /// Decode / verification sizes: one fused gate+up+SwiGLU matvec, then the down projection (two levels).
    /// Prefill sizes: gate and up GEMMs, SwiGLU, down GEMM.
    pub fn forward(&self, k: &mut Kernels, p: &Pass, t: usize, x: View, sc: &MlpScratch, out: View) -> Result<(), String> {
        p.concurrent("mlp");
        if t <= 8 && std::env::var("BOZEN_NO_MLPFUSE").is_err() {
            k.qmv_gate_up(p, &self.gate, &self.up, t, 1, None, x, v(&sc.act))?;
        } else {
            linear(k, p, &self.gate, t, x, v(&sc.gate))?;
            linear(k, p, &self.up, t, x, v(&sc.up))?;
            p.barrier();
            k.swiglu(p, t * self.gate.n, v(&sc.gate), v(&sc.up), v(&sc.act))?;
        }
        p.barrier();
        linear(k, p, &self.down, t, v(&sc.act), out)?;
        p.barrier();
        p.set_auto_barrier(true);
        Ok(())
    }
}
