//! Vision tower kernel set of Qwen3.8-Flash-Next (`qwen4_moe`): Qwen3-VL ViT (27 blocks, 1152 hidden, 16 x 72 heads).
use super::*;

const VIT_SRC: &str = include_str!("msl/vit.metal");

pub struct VitKernels {
    pub dev: Device,
    cache: HashMap<String, Pipeline>,
}

impl VitKernels {
    pub fn new(dev: Device) -> Self { Self { dev, cache: HashMap::new() } }
    fn pso(&mut self, key: &str, src: &str, func: &str) -> Result<Pipeline, String> {
        pipeline(&self.dev, &mut self.cache, format!("qwen4_moe_vision/{key}"), src, func)
    }
    pub fn begin(&self) -> Result<Pass, String> { super::begin(&self.dev) }

    /// c[m, n] = a[m, k] . w[n, k]^T (bf16, fp32 accumulate, tensor units)
    pub fn gemm(&mut self, p: &Pass, m: usize, n: usize, k: usize, a: View, w: View, c: View) -> Result<(), String> {
        let (bm, bn, sg) = (64, 64, 4);
        let src = format!("#define BM {bm}\n#define BN {bn}\n#define SG {sg}\n{VIT_SRC}");
        let pso = self.pso(&format!("gemm_{bm}_{bn}_{sg}"), &src, "vit_gemm")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, a, 0); set_view(p, w, 1); set_view(p, c, 2); set_u32(p, m as u32, 3); set_u32(p, n as u32, 4); set_u32(p, k as u32, 5);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(n.div_ceil(bn), m.div_ceil(bm)), size(sg * 32, 1));
        Ok(())
    }
    /// y = act(x + bias) (+ res); act 0 none, 1 gelu(tanh), 2 gelu(erf)
    pub fn bias_act(&mut self, p: &Pass, m: usize, n: usize, x: View, bias: View, act: u32, res: Option<View>, y: View) -> Result<(), String> {
        let pso = self.pso("bias_act", VIT_SRC, "vit_bias_act")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, x, 0); set_view(p, bias, 1); set_view(p, res.unwrap_or(x), 2); set_view(p, y, 3);
        set_u32(p, n as u32, 4); set_u32(p, act, 5); set_u32(p, res.is_some() as u32, 6);
        p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(n, m), size(256.min(n), 1));
        Ok(())
    }
    pub fn layernorm(&mut self, p: &Pass, m: usize, d: usize, eps: f32, x: View, w: View, b: View, y: View) -> Result<(), String> {
        let pso = self.pso("layernorm", VIT_SRC, "vit_layernorm")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, x, 0); set_view(p, w, 1); set_view(p, b, 2); set_view(p, y, 3); set_u32(p, d as u32, 4); set_f32(p, eps, 5);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(m, 1), size(256, 1));
        Ok(())
    }
    /// qkv [n][3][16][72] -> rotated q, k and v, head-major padded [16][n][80]; tab [n][36] fp32 angles
    pub fn rope_split(&mut self, p: &Pass, n: usize, qkv: View, tab: View, q: View, k: View, v: View) -> Result<(), String> {
        let pso = self.pso("rope_split", VIT_SRC, "vit_rope_split")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, qkv, 0); set_view(p, tab, 1); set_view(p, q, 2); set_view(p, k, 3); set_view(p, v, 4); set_u32(p, n as u32, 5);
        p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(MTLSize { width: 80, height: 16, depth: n }, MTLSize { width: 80, height: 1, depth: 1 });
        Ok(())
    }
    /// non-causal attention over one image's n tokens; out [n][16 * 72]
    pub fn flash(&mut self, p: &Pass, n: usize, q: View, k: View, v: View, out: View) -> Result<(), String> {
        let sg = 4;
        let src = format!("#define BM 64\n#define BN 64\n#define SG {sg}\n{VIT_SRC}");
        let pso = self.pso(&format!("flash_{sg}"), &src, "vit_flash")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, q, 0); set_view(p, k, 1); set_view(p, v, 2); set_view(p, out, 3); set_u32(p, n as u32, 4); set_f32(p, 72f32.powf(-0.5), 5);
        p.pre(); p.enc.dispatchThreadgroups_threadsPerThreadgroup(size(n.div_ceil(64), 16), size(sg * 32, 1));
        Ok(())
    }
    /// hidden[pos[i]][s][:] = feat[i][:] for s < hcs
    pub fn scatter(&mut self, p: &Pass, rows: usize, h: usize, hcs: usize, feat: View, pos: View, hidden: View) -> Result<(), String> {
        let pso = self.pso("scatter", VIT_SRC, "vit_scatter")?;
        p.enc.setComputePipelineState(&pso);
        set_view(p, feat, 0); set_view(p, pos, 1); set_view(p, hidden, 2); set_u32(p, h as u32, 3); set_u32(p, hcs as u32, 4);
        p.pre(); p.enc.dispatchThreads_threadsPerThreadgroup(size(h, rows), size(256, 1));
        Ok(())
    }
}
