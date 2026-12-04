//! Hyper-connection gated residual (Qwen4ExpGatedResidual).
use super::gdn::{linear, PAD};
use crate::Store;
use kernels::qwen4_moe::Kernels;
use kernels::{Pass, QWeight, View};
use metal_rt::{Buffer, Device};

pub const H: usize = 2048;
pub const HC: usize = 4;
pub const LOWRANK: usize = 256;
/// Token counts up to this use the fused kernels (decode / speculative verification).
pub const FUSED_MAX_T: usize = 8;

/// Where the pending residual branch comes from: a materialized buffer, or the un-combined MoE pieces.
#[derive(Clone, Copy)]
pub enum Pending<'a> { Branch(View<'a>), Moe { down: View<'a>, scores: View<'a>, shared: View<'a>, sgate: View<'a> } }

pub struct HcWeights<'a> { pub norm_w: View<'a>, pub down: QWeight<'a>, pub up: QWeight<'a>, pub inj: Option<QWeight<'a>> }
impl<'a> HcWeights<'a> {
    pub fn load(st: &'a Store, prefix: &str, combine: bool) -> Result<Self, String> {
        Ok(Self { norm_w: st.view(&format!("{prefix}.hc_norm.weight"))?, down: st.qweight(&format!("{prefix}.input_mix_weight_down"))?,
                  up: st.qweight(&format!("{prefix}.input_mix_weight_up"))?,
                  inj: if combine { Some(st.qweight(&format!("{prefix}.block_inject_weight"))?) } else { None } })
    }
}

pub struct HcScratch { pub rms: Buffer, pub normed: Buffer, pub d: Buffer, pub act: Buffer, pub up: Buffer, pub raw: Buffer }
impl HcScratch {
    pub fn new(dev: &Device, max_t: usize) -> Result<Self, String> {
        let r = max_t.div_ceil(PAD) * PAD;
        Ok(Self { rms: dev.alloc(r * 4 * 4)?, normed: dev.alloc(r * HC * H * 2)?, d: dev.alloc(r * LOWRANK * 2)?, act: dev.alloc(r * LOWRANK * 2)?, up: dev.alloc(r * HC * H * 2)?, raw: dev.alloc(r * 16 * 2)? })
    }
}
fn v(b: &Buffer) -> View<'_> { View::new(b) }

impl HcWeights<'_> {
    /// hyper: [t, 4H] -> mixed [t, H]; injw [t, 4] when this block has an injection head.
    /// Levels: norm | down + inj | act + gate | up | mix  (independent kernels share a level).
    pub fn mix(&self, k: &mut Kernels, p: &Pass, t: usize, hyper: View, sc: &HcScratch, mixed: View, injw: Option<View>) -> Result<(), String> {
        self.mix_with(k, p, t, hyper, sc, mixed, injw, t <= FUSED_MAX_T && std::env::var("BOZEN_NO_HCFUSE").is_err())
    }

    /// Like `mix`, but first applies a pending residual injection `hyper += branch * pending_injw` (fused into the norm for
    /// decode-sized batches, an explicit kernel otherwise). `injw` (the new block's injection weights) may alias `pending_injw`:
    /// it is only overwritten after the norm has consumed the old values.
    #[allow(clippy::too_many_arguments)]
    pub fn mix_pending(&self, k: &mut Kernels, p: &Pass, t: usize, hyper: View, branch: View, pending_injw: View, sc: &HcScratch, mixed: View, injw: Option<View>) -> Result<(), String> {
        self.mix_pending_src(k, p, t, hyper, Pending::Branch(branch), pending_injw, sc, mixed, injw)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mix_pending_src(&self, k: &mut Kernels, p: &Pass, t: usize, hyper: View, src: Pending, pending_injw: View, sc: &HcScratch, mixed: View, injw: Option<View>) -> Result<(), String> {
        let fused = t <= FUSED_MAX_T && std::env::var("BOZEN_NO_HCFUSE").is_err() && self.up.k == LOWRANK && self.down.k == HC * H;
        self.mix_pending_src_f(k, p, t, hyper, src, pending_injw, sc, mixed, injw, fused)
    }

    /// `mix_pending_src` with the fused (matvec) / GEMM choice made by the caller (batched decode uses the fused path up to 32 rows).
    #[allow(clippy::too_many_arguments)]
    pub fn mix_pending_src_f(&self, k: &mut Kernels, p: &Pass, t: usize, hyper: View, src: Pending, pending_injw: View, sc: &HcScratch, mixed: View, injw: Option<View>, fused: bool) -> Result<(), String> {
        let fused = fused && self.up.k == LOWRANK && self.down.k == HC * H;
        if !fused {
            let Pending::Branch(branch) = src else { panic!("MoE-deferred combine requires the fused path") };
            if std::env::var("BOZEN_NO_PFFUSE").is_err() {
                // prefill: residual injection + RMSNorm in one pass (identical rounding), then the GEMM-based mixing
                p.concurrent("hc");
                k.rmsnorm_inject(p, t, 1e-6, hyper, branch, pending_injw, self.norm_w, v(&sc.normed))?;
                p.barrier();
                return self.mix_tail(k, p, t, hyper, sc, mixed, injw);
            }
            inject(k, p, t, branch, hyper, pending_injw, hyper)?;
            return self.mix_with(k, p, t, hyper, sc, mixed, injw, false);
        }
        p.concurrent("hc");
        match src {
            Pending::Branch(branch) => k.rmsnorm_inject(p, t, 1e-6, hyper, branch, pending_injw, self.norm_w, v(&sc.normed))?,
            Pending::Moe { down, scores, shared, sgate } => k.rmsnorm_inject_moe(p, t, 1e-6, hyper, down, scores, shared, sgate, pending_injw, self.norm_w, v(&sc.normed))?,
        }
        p.barrier();
        k.hc_norm_matvec(p, 0, t, v(&sc.normed), self.norm_w, &self.down, v(&sc.act), v(&sc.rms))?;
        if let (Some(inj), Some(w)) = (&self.inj, injw) { k.hc_norm_matvec(p, 1, t, v(&sc.normed), self.norm_w, inj, w, v(&sc.rms))?; }
        p.barrier();
        k.hc_up_mix(p, t, v(&sc.act), v(&sc.normed), self.norm_w, v(&sc.rms), &self.up, mixed)?;
        p.barrier();
        p.set_auto_barrier(true);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mix_with(&self, k: &mut Kernels, p: &Pass, t: usize, hyper: View, sc: &HcScratch, mixed: View, injw: Option<View>, fused: bool) -> Result<(), String> {
        if fused && self.up.k == LOWRANK && self.down.k == HC * H {
            // 3 levels: [norm] -> [down+act | inj+gate] -> [up+mix]
            p.concurrent("hc");
            k.rmsnorm(p, t, HC * H, H, 1e-6, hyper, self.norm_w, v(&sc.normed))?;
            p.barrier();
            k.hc_norm_matvec(p, 0, t, v(&sc.normed), self.norm_w, &self.down, v(&sc.act), v(&sc.rms))?;
            if let (Some(inj), Some(w)) = (&self.inj, injw) { k.hc_norm_matvec(p, 1, t, v(&sc.normed), self.norm_w, inj, w, v(&sc.rms))?; }
            p.barrier();
            k.hc_up_mix(p, t, v(&sc.act), v(&sc.normed), self.norm_w, v(&sc.rms), &self.up, mixed)?;
            p.barrier();
            p.set_auto_barrier(true);
            return Ok(());
        }
        p.concurrent("hc");
        k.rmsnorm(p, t, HC * H, H, 1e-6, hyper, self.norm_w, v(&sc.normed))?;
        p.barrier();
        self.mix_tail(k, p, t, hyper, sc, mixed, injw)
    }

    /// GEMM-based mixing given the already-normalized input in `sc.normed` (non-fused path, prefill-sized t).
    #[allow(clippy::too_many_arguments)]
    fn mix_tail(&self, k: &mut Kernels, p: &Pass, t: usize, _hyper: View, sc: &HcScratch, mixed: View, injw: Option<View>) -> Result<(), String> {
        let splits: usize = std::env::var("HC_SPLITK").ok().and_then(|x| x.parse().ok()).unwrap_or(1);
        let sk = t >= 32 && splits > 1 && self.down.n == LOWRANK && self.down.k == HC * H && self.down.k % (splits * 128) == 0;
        if sk { k.qgemm_splitk(p, kernels::qwen4_moe::QGemmCfg { bm: 128, bn: 64, bk: 128, sg: 8 }, splits, &self.down, t, v(&sc.normed), v(&sc.up))?; }
        else { linear(k, p, &self.down, t, v(&sc.normed), v(&sc.d))?; }
        let with_inj = if let (Some(inj), Some(_)) = (&self.inj, injw) { k.qmv(p, inj, t, v(&sc.normed), v(&sc.raw))?; true } else { false };
        p.barrier();
        if sk { k.hc_activate_sk(p, t * LOWRANK, HC as u32, splits, v(&sc.up), v(&sc.act))?; }
        else { k.hc_activate(p, t * LOWRANK, HC as u32, v(&sc.d), v(&sc.act))?; }
        if with_inj { k.hc_inj_gate(p, t * HC, HC as u32, v(&sc.raw), injw.unwrap())?; }
        p.barrier();
        if t >= 32 && self.up.n == HC * H && self.up.k == LOWRANK && std::env::var("BOZEN_NO_UPMIX").is_err() {
            k.qgemm_mix(p, kernels::qwen4_moe::QGemmCfg { bm: 128, bn: 64, bk: 64, sg: 8 }, &self.up, t, v(&sc.act), v(&sc.normed), mixed)?;
        } else {
            linear(k, p, &self.up, t, v(&sc.act), v(&sc.up))?;
            p.barrier();
            k.hc_mix(p, t, H, HC as u32, v(&sc.up), v(&sc.normed), mixed)?;
        }
        p.barrier();
        p.set_auto_barrier(true);
        Ok(())
    }
}

/// hidden[t,s,:] = hyper[t,s,:] + branch[t,:] * injw[t,s]   (in place when out == hyper)
pub fn inject(k: &mut Kernels, p: &Pass, t: usize, branch: View, hyper: View, injw: View, out: View) -> Result<(), String> {
    k.hc_inject(p, t, H, HC as u32, branch, hyper, injw, out)
}

impl HcWeights<'_> {
    /// Prefill mix_pending with one timed pass per sub-stage (profiling only).
    #[allow(clippy::too_many_arguments)]
    pub fn mix_pending_timed(&self, k: &mut Kernels, t: usize, hyper: View, branch: View, pending_injw: View, sc: &HcScratch, mixed: View, injw: Option<View>, acc: &mut std::collections::BTreeMap<String, f64>) -> Result<(), String> {
        let mut tm = |k: &mut Kernels, name: &str, f: &mut dyn FnMut(&mut Kernels, &Pass) -> Result<(), String>| -> Result<(), String> {
            let p = k.begin()?; f(k, &p)?; *acc.entry(format!("hc: {name}")).or_default() += p.finish_timed()?; Ok(()) };
        tm(k, "rmsnorm+inject", &mut |k, p| k.rmsnorm_inject(p, t, 1e-6, hyper, branch, pending_injw, self.norm_w, v(&sc.normed)))?;
        tm(k, "down gemm (N=256)", &mut |k, p| super::gdn::linear(k, p, &self.down, t, v(&sc.normed), v(&sc.d)))?;
        let with_inj = self.inj.is_some() && injw.is_some();
        if with_inj { tm(k, "inj qmv", &mut |k, p| k.qmv(p, self.inj.as_ref().unwrap(), t, v(&sc.normed), v(&sc.raw)))?; }
        tm(k, "activate (+inj gate)", &mut |k, p| { k.hc_activate(p, t * LOWRANK, HC as u32, v(&sc.d), v(&sc.act))?; if with_inj { k.hc_inj_gate(p, t * HC, HC as u32, v(&sc.raw), injw.unwrap())?; } Ok(()) })?;
        tm(k, "up gemm + mix", &mut |k, p| k.qgemm_mix(p, kernels::qwen4_moe::QGemmCfg { bm: 128, bn: 64, bk: 64, sg: 8 }, &self.up, t, v(&sc.act), v(&sc.normed), mixed))?;
        Ok(())
    }
}
