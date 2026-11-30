//! Qwen3.5 dense SwiGLU MLP: down(swiglu(gate(x), up(x))).
use super::*;
use kernels::qwen35::Kernels;
use kernels::{Pass, QWeight, View};
use metal_rt::{Buffer, Device};

pub struct MlpWeights<'a> { pub gate: QWeight<'a>, pub up: QWeight<'a>, pub down: QWeight<'a> }

impl<'a> MlpWeights<'a> {
    pub fn load(st: &'a Store, pre: &str) -> Result<Self, String> {
        Ok(Self { gate: st.qweight(&format!("{pre}.mlp.gate_proj"))?, up: st.qweight(&format!("{pre}.mlp.up_proj"))?,
                  down: st.qweight(&format!("{pre}.mlp.down_proj"))? })
    }
}

pub struct MlpScratch { pub gate: Buffer, pub up: Buffer }
impl MlpScratch {
    pub fn new(dev: &Device, max_t: usize) -> Result<Self, String> {
        Ok(Self { gate: dev.alloc(max_t * INTER * 2)?, up: dev.alloc(max_t * INTER * 2)? })
    }
}

impl MlpWeights<'_> {
    /// y = down(swiglu(gate(x), up(x))). Decode uses the fused gate+up+SwiGLU matvec; prefill uses two GEMMs (the weights
    /// must be read once per chunk, not once per token).
    pub fn forward(&self, k: &mut Kernels, p: &Pass, t: usize, x: View, sc: &MlpScratch, out: View) -> Result<(), String> {
        if t >= GEMM_MIN_T {
            linear(k, p, &self.gate, t, x, v(&sc.gate))?;
            linear(k, p, &self.up, t, x, v(&sc.up))?;
            k.swiglu(p, t * INTER, v(&sc.gate), v(&sc.up), v(&sc.gate))?;
        } else if t > 1 && qvnax_route(&self.gate, t) && k.qvnax_group(p, &[self.gate, self.up], true, t, x, &[v(&sc.gate), v(&sc.up)])? {
            // verify rows: gate + up + SwiGLU in one packed dispatch + its split-K combine (Kernels::pack_verify)
        } else if t == 1 {
            k.qmv_gate_up(p, &self.gate, &self.up, 1, x, v(&sc.gate))?;   // gate+up+SwiGLU in one dispatch
        } else if t < super::model::VERIFY_ROWS && std::env::var("Q35_NO_GUMT").is_err() {
            // 2..=4 verify rows: fused multi-row gate+up+SwiGLU (activations loaded once for both matrices), measured
            // 0.2-1 ms faster per pass than gate/up + swiglu; at 5 rows the staged NAX kernel (via `linear`) wins
            k.qmv_gate_up_mt(p, &self.gate, &self.up, t, x, v(&sc.gate))?;
        } else {
            // 2..31 rows (speculative verify): `linear` routes through the staged NAX kernel — the weights are read
            // (and dequantized) once for the whole row batch
            linear(k, p, &self.gate, t, x, v(&sc.gate))?;
            linear(k, p, &self.up, t, x, v(&sc.up))?;
            k.swiglu(p, t * INTER, v(&sc.gate), v(&sc.up), v(&sc.gate))?;
        }
        linear(k, p, &self.down, t, v(&sc.gate), out)
    }
}
