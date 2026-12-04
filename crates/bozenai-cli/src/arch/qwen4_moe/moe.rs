//! Sparse MoE block with shared expert (Qwen4ExpSparseMoeBlock).
use super::gdn::{linear, PAD};
use crate::Store;
use kernels::qwen4_moe::Kernels;
use kernels::{Pass, QWeight, View};
use metal_rt::{Buffer, Device};

pub const H: usize = 2048;
pub const E: usize = 256;
pub const TK: usize = 8;
pub const SI: usize = 512;

pub struct MoeWeights<'a> {
    pub gate_w: View<'a>, pub up: QWeight<'a>, pub gate: QWeight<'a>, pub down: QWeight<'a>,
    pub s_gate: QWeight<'a>, pub s_up: QWeight<'a>, pub s_down: QWeight<'a>, pub s_g: QWeight<'a>,
    /// transposed (scale, bias) tables of gate / up / down for the fragment A8 kernel, built on first use
    pub tm: [std::sync::OnceLock<Buffer>; 3],
}
impl<'a> MoeWeights<'a> {
    pub fn load(st: &'a Store, pre: &str) -> Result<Self, String> {
        Ok(Self { gate_w: st.view(&format!("{pre}.gate.weight"))?,
            up: st.qweight(&format!("{pre}.switch_mlp.up_proj"))?, gate: st.qweight(&format!("{pre}.switch_mlp.gate_proj"))?, down: st.qweight(&format!("{pre}.switch_mlp.down_proj"))?,
            s_gate: st.qweight(&format!("{pre}.shared_expert.gate_proj"))?, s_up: st.qweight(&format!("{pre}.shared_expert.up_proj"))?,
            s_down: st.qweight(&format!("{pre}.shared_expert.down_proj"))?, s_g: st.qweight(&format!("{pre}.shared_expert_gate"))?, tm: Default::default() })
    }
}

pub struct MoeScratch { pub sorted_pair: Buffer, pub tiles: Buffer, pub ntiles: Buffer, pub act_sorted: Buffer, pub logits: Buffer, pub inds: Buffer, pub scores: Buffer, pub up: Buffer, pub gt: Buffer, pub act: Buffer, pub down: Buffer, pub sg: Buffer, pub su: Buffer, pub sact: Buffer, pub shared: Buffer, pub sgate: Buffer, pub qa: Buffer, pub sa: Buffer, pub ra: Buffer, pub qa2: Buffer, pub sa2: Buffer, pub ra2: Buffer }
impl MoeScratch {
    pub fn new(dev: &Device, max_t: usize) -> Result<Self, String> {
        let r = max_t.div_ceil(PAD) * PAD;
        let a = |n: usize| dev.alloc(n * 2);
        Ok(Self { sorted_pair: dev.alloc(r * TK * 4)?, tiles: dev.alloc((r * TK / 32 + 520) * 16)?, ntiles: dev.alloc(16)?, act_sorted: a(r * TK * SI)?, logits: a(r * E)?, inds: dev.alloc(r * TK * 4)?, scores: a(r * TK)?, up: a(r * TK * SI)?, gt: a(r * TK * SI)?, act: a(r * TK * SI)?,
                  down: a(r * TK * H)?, sg: a(r * SI)?, su: a(r * SI)?, sact: a(r * SI)?, shared: a(r * H)?, sgate: a(r)?, qa: dev.alloc(r * H)?, sa: dev.alloc(r * (H / 64) * 8)?, ra: dev.alloc(r * (H / 64) * 4)?, qa2: dev.alloc(r * TK * SI)?, sa2: dev.alloc(r * TK * (SI / 64) * 8)?, ra2: dev.alloc(r * TK * (SI / 64) * 4)? })
    }
}
fn v(b: &Buffer) -> View<'_> { View::new(b) }

/// Batch size from which the sorted tensor-op path beats the per-row gather matvec.
pub const PREFILL_MIN_T: usize = 24;
pub fn a8_enabled() -> bool { static A: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *A.get_or_init(|| std::env::var("BOZEN_EXACT").is_err() && std::env::var("BOZEN_A8").map(|v| v != "0").unwrap_or(true)) }
fn a8_gate_up_only() -> bool { static A: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *A.get_or_init(|| std::env::var("BOZEN_A8_DOWN").map(|v| v == "0").unwrap_or(false)) }
pub fn a8f_rb() -> usize { static A: std::sync::OnceLock<usize> = std::sync::OnceLock::new(); *A.get_or_init(|| std::env::var("A8F_RB").ok().and_then(|v| v.parse().ok()).unwrap_or(1)) }
pub fn a8f_enabled() -> bool { static A: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *A.get_or_init(|| std::env::var("BOZEN_A8F").map(|v| v != "0").unwrap_or(true)) }
fn cfg() -> (usize, usize, usize, usize) {
    static C: std::sync::OnceLock<(usize, usize, usize, usize)> = std::sync::OnceLock::new();
    *C.get_or_init(|| {
        let g = |n: &str, d: usize| std::env::var(n).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
        (g("MOE_BM", 32), g("MOE_BN", 64), g("MOE_BK", 64), g("MOE_SG", 4))
    })
}

impl MoeWeights<'_> {
    pub fn forward(&self, k: &mut Kernels, p: &Pass, t: usize, x: View, sc: &MoeScratch, out: View) -> Result<(), String> {
        let prefill = std::env::var("MOE_FORCE_DECODE").is_err() && t >= PREFILL_MIN_T;
        let fused = !prefill && t <= 8 && std::env::var("BOZEN_NO_MOEFUSE").is_err();
        self.forward_path(k, p, t, x, sc, out, prefill, fused, false)
    }

    /// Decode-only: stop before the combine (the consumer folds it into its norm kernel). Requires the fused path.
    pub fn forward_nocombine(&self, k: &mut Kernels, p: &Pass, t: usize, x: View, sc: &MoeScratch) -> Result<(), String> {
        self.forward_path(k, p, t, x, sc, x, false, true, true)
    }

    /// Levels: router + shared proj | topk + shared swiglu | expert up/gate + shared down | swiglu | expert down | combine.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_path(&self, k: &mut Kernels, p: &Pass, t: usize, x: View, sc: &MoeScratch, out: View, prefill: bool, fused: bool, skip_combine: bool) -> Result<(), String> {
        if fused {
            // 5 levels: router + shared(gate+up+swiglu) + shared gate | topk | experts(gate+up+swiglu) + shared down | experts down | combine
            p.concurrent("moe");
            k.gemv_bf16(p, t, E, H, x, self.gate_w, v(&sc.logits))?;
            k.qmv_gate_up(p, &self.s_gate, &self.s_up, t, 1, None, x, v(&sc.sact))?;
            k.qmv(p, &self.s_g, t, x, v(&sc.sgate))?;
            p.barrier();
            k.router_topk(p, t, E, TK, v(&sc.logits), v(&sc.inds), v(&sc.scores))?;
            p.barrier();
            k.qmv_gate_up(p, &self.gate, &self.up, t * TK, TK as u32, Some(v(&sc.inds)), x, v(&sc.act))?;
            linear(k, p, &self.s_down, t, v(&sc.sact), v(&sc.shared))?;
            p.barrier();
            k.qmv_gather(p, &self.down, t * TK, 1, v(&sc.inds), v(&sc.act), v(&sc.down))?;
            p.barrier();
            if !skip_combine { k.moe_combine(p, t, H, TK, v(&sc.down), v(&sc.scores), v(&sc.shared), v(&sc.sgate), out)?; p.barrier(); }
            p.set_auto_barrier(true);
            return Ok(());
        }
        let skip = std::env::var("MOE_SKIP").unwrap_or_default();
        p.concurrent("moe");
        if t >= 32 { k.gemm_mpp(p, 64, 64, 4, t, E, H, x, self.gate_w, v(&sc.logits))?; } else { k.gemv_bf16(p, t, E, H, x, self.gate_w, v(&sc.logits))?; }
        if !skip.contains("shared") { linear(k, p, &self.s_gate, t, x, v(&sc.sg))?;
        linear(k, p, &self.s_up, t, x, v(&sc.su))?; }
        k.qmv(p, &self.s_g, t, x, v(&sc.sgate))?;
        let a8 = prefill && a8_enabled() && (self.gate.bits == 6 || (self.gate.bits == 4 && a8f_enabled())) && self.gate.group_size == 64 && self.up.bits == self.gate.bits && self.up.group_size == 64 && t >= 128;
        if a8 { k.act_quant(p, t, H, x, v(&sc.qa), v(&sc.sa), v(&sc.ra))?; }
        p.barrier();
        k.router_topk(p, t, E, TK, v(&sc.logits), v(&sc.inds), v(&sc.scores))?;
        k.swiglu(p, t * SI, v(&sc.sg), v(&sc.su), v(&sc.sact))?;
        p.barrier();
        if prefill {
            let (mut bm, bn, bk, sg) = cfg();
            if a8 && a8f_enabled() { bm = 32 * a8f_rb(); }
            let max_tiles = (t * TK).div_ceil(bm) + E;
            k.moe_sort(p, t * TK, bm, v(&sc.inds), v(&sc.sorted_pair), v(&sc.tiles), v(&sc.ntiles))?;
            if !skip.contains("shared") { linear(k, p, &self.s_down, t, v(&sc.sact), v(&sc.shared))?; }
            p.barrier();
            if skip.contains("gate") {} else if a8 && a8f_enabled() {
                let tg = self.tm[0].get_or_init(|| k.a8_meta_build(&self.gate, E).expect("a8 meta")); let tu = self.tm[1].get_or_init(|| k.a8_meta_build(&self.up, E).expect("a8 meta"));
                k.moe_gemm_a8f(p, 0, max_tiles, &self.gate, Some(&self.up), v(tg), Some(v(tu)), v(&sc.qa), v(&sc.sa), v(&sc.act_sorted), v(&sc.sorted_pair), v(&sc.tiles), v(&sc.ntiles))?;
            }
            else if a8 { k.moe_gemm_a8(p, 0, bm, bn, sg, max_tiles, &self.gate, Some(&self.up), v(&sc.qa), v(&sc.sa), v(&sc.ra), v(&sc.act_sorted), v(&sc.sorted_pair), v(&sc.tiles), v(&sc.ntiles))?; }
            else { k.moe_gemm(p, 0, bm, bn, bk, sg, max_tiles, &self.gate, Some(&self.up), x, v(&sc.act_sorted), v(&sc.sorted_pair), v(&sc.tiles), v(&sc.ntiles))?; }
            p.barrier();
            if skip.contains("down") {} else if a8 && (self.down.bits == 6 || (self.down.bits == 4 && a8f_enabled())) && self.down.group_size == 64 && !a8_gate_up_only() {
                k.act_quant(p, t * TK, SI, v(&sc.act_sorted), v(&sc.qa2), v(&sc.sa2), v(&sc.ra2))?;
                p.barrier();
                if a8f_enabled() {
                    let td = self.tm[2].get_or_init(|| k.a8_meta_build(&self.down, E).expect("a8 meta"));
                    k.moe_gemm_a8f(p, 1, max_tiles, &self.down, None, v(td), None, v(&sc.qa2), v(&sc.sa2), v(&sc.down), v(&sc.sorted_pair), v(&sc.tiles), v(&sc.ntiles))?;
                }
                else { k.moe_gemm_a8(p, 1, bm, bn, sg, max_tiles, &self.down, None, v(&sc.qa2), v(&sc.sa2), v(&sc.ra2), v(&sc.down), v(&sc.sorted_pair), v(&sc.tiles), v(&sc.ntiles))?; }
            } else {
                k.moe_gemm(p, 1, bm, bn, bk, sg, max_tiles, &self.down, None, v(&sc.act_sorted), v(&sc.down), v(&sc.sorted_pair), v(&sc.tiles), v(&sc.ntiles))?;
            }
        } else {
            k.qmv_gather(p, &self.up, t * TK, TK as u32, v(&sc.inds), x, v(&sc.up))?;
            k.qmv_gather(p, &self.gate, t * TK, TK as u32, v(&sc.inds), x, v(&sc.gt))?;
            linear(k, p, &self.s_down, t, v(&sc.sact), v(&sc.shared))?;
            p.barrier();
            k.swiglu(p, t * TK * SI, v(&sc.gt), v(&sc.up), v(&sc.act))?;
            p.barrier();
            k.qmv_gather(p, &self.down, t * TK, 1, v(&sc.inds), v(&sc.act), v(&sc.down))?;
        }
        p.barrier();
        k.moe_combine(p, t, H, TK, v(&sc.down), v(&sc.scores), v(&sc.shared), v(&sc.sgate), out)?;
        p.barrier();
        p.set_auto_barrier(true);
        Ok(())
    }
}

impl MoeWeights<'_> {
    /// A8F prefill path with one timed pass per sub-stage (profiling only).
    pub fn forward_timed(&self, k: &mut Kernels, t: usize, x: View, sc: &MoeScratch, out: View, acc: &mut std::collections::BTreeMap<String, f64>) -> Result<(), String> {
        let mut tm = |k: &mut Kernels, name: &str, f: &mut dyn FnMut(&mut Kernels, &Pass) -> Result<(), String>| -> Result<(), String> {
            let p = k.begin()?; f(k, &p)?; *acc.entry(format!("moe: {name}")).or_default() += p.finish_timed()?; Ok(()) };
        let bm = 32 * a8f_rb();
        let max_tiles = (t * TK).div_ceil(bm) + E;
        tm(k, "router gemm", &mut |k, p| k.gemm_mpp(p, 64, 64, 4, t, E, H, x, self.gate_w, v(&sc.logits)))?;
        tm(k, "shared gate+up", &mut |k, p| { linear(k, p, &self.s_gate, t, x, v(&sc.sg))?; linear(k, p, &self.s_up, t, x, v(&sc.su))?; k.qmv(p, &self.s_g, t, x, v(&sc.sgate)) })?;
        tm(k, "act quant", &mut |k, p| k.act_quant(p, t, H, x, v(&sc.qa), v(&sc.sa), v(&sc.ra)))?;
        tm(k, "topk+swiglu", &mut |k, p| { k.router_topk(p, t, E, TK, v(&sc.logits), v(&sc.inds), v(&sc.scores))?; k.swiglu(p, t * SI, v(&sc.sg), v(&sc.su), v(&sc.sact)) })?;
        tm(k, "sort", &mut |k, p| k.moe_sort(p, t * TK, bm, v(&sc.inds), v(&sc.sorted_pair), v(&sc.tiles), v(&sc.ntiles)))?;
        tm(k, "shared down", &mut |k, p| linear(k, p, &self.s_down, t, v(&sc.sact), v(&sc.shared)))?;
        tm(k, "experts gate+up", &mut |k, p| {
            let tg = self.tm[0].get_or_init(|| k.a8_meta_build(&self.gate, E).expect("a8 meta")); let tu = self.tm[1].get_or_init(|| k.a8_meta_build(&self.up, E).expect("a8 meta"));
            k.moe_gemm_a8f(p, 0, max_tiles, &self.gate, Some(&self.up), v(tg), Some(v(tu)), v(&sc.qa), v(&sc.sa), v(&sc.act_sorted), v(&sc.sorted_pair), v(&sc.tiles), v(&sc.ntiles)) })?;
        tm(k, "act quant 2", &mut |k, p| k.act_quant(p, t * TK, SI, v(&sc.act_sorted), v(&sc.qa2), v(&sc.sa2), v(&sc.ra2)))?;
        tm(k, "experts down", &mut |k, p| { let td = self.tm[2].get_or_init(|| k.a8_meta_build(&self.down, E).expect("a8 meta"));
            k.moe_gemm_a8f(p, 1, max_tiles, &self.down, None, v(td), None, v(&sc.qa2), v(&sc.sa2), v(&sc.down), v(&sc.sorted_pair), v(&sc.tiles), v(&sc.ntiles)) })?;
        tm(k, "combine", &mut |k, p| k.moe_combine(p, t, H, TK, v(&sc.down), v(&sc.scores), v(&sc.shared), v(&sc.sgate), out))?;
        Ok(())
    }
}
