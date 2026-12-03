//! EmbeddingGemma 2 vision path: image preprocessing (aspect-preserving bicubic resize to a 48-pixel grid within a patch budget,
//! 16x16 patches), the Gemma 4 vision encoder (16 layers, 2-D RoPE, bf16 weights), 3x3 average pooling and the projection into the
//! text width. Produces the "soft tokens" that replace the `<|image|>` placeholder embeddings of the text tower.
use crate::Store;
use kernels::egemma2::{AttnGeom, Kernels};
use kernels::{QWeight, View};
use metal_rt::{Buffer, Device};
use serde_json::Value;

#[derive(Clone, Debug)]
pub struct VitDims {
    pub hidden: usize, pub inter: usize, pub layers: usize, pub heads: usize, pub head_dim: usize, pub patch: usize, pub pool: usize,
    pub pos_table: usize, pub eps: f32, pub rope_base: f32, pub text_hidden: usize,
    /// soft-token budget per image (the processor's `max_soft_tokens`); the patch budget is `max_soft * pool^2`
    pub max_soft: usize,
    /// video frames: soft-token budget per frame and the most frames kept (uniformly sampled)
    pub video_max_soft: usize, pub max_frames: usize,
}
impl VitDims {
    pub fn from_config(c: &Value, model_dir: &std::path::Path) -> Result<Option<Self>, String> {
        let v = &c["vision_config"];
        if !v.is_object() { return Ok(None); }
        let u = |k: &str| v[k].as_u64().map(|x| x as usize).ok_or(format!("vision_config.{k} missing"));
        let pc: Value = std::fs::read(model_dir.join("processor_config.json")).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or(Value::Null);
        let ip = &pc["image_processor"];
        let d = Self { hidden: u("hidden_size")?, inter: u("intermediate_size")?, layers: u("num_hidden_layers")?, heads: u("num_attention_heads")?, head_dim: u("head_dim")?,
                       patch: ip["patch_size"].as_u64().map(|x| x as usize).unwrap_or(u("patch_size")?), pool: ip["pooling_kernel_size"].as_u64().map(|x| x as usize).unwrap_or(u("pooling_kernel_size")?),
                       pos_table: u("position_embedding_size")?, eps: v["rms_norm_eps"].as_f64().unwrap_or(1e-6) as f32,
                       rope_base: v["rope_parameters"]["rope_theta"].as_f64().unwrap_or(100.0) as f32, text_hidden: c["text_config"]["hidden_size"].as_u64().unwrap_or(512) as usize,
                       max_soft: ip["max_soft_tokens"].as_u64().map(|x| x as usize).unwrap_or(280),
                       video_max_soft: pc["video_processor"]["max_soft_tokens"].as_u64().map(|x| x as usize).unwrap_or(140),
                       max_frames: pc["video_processor"]["max_frames"].as_u64().map(|x| x as usize).unwrap_or(32) };
        if v["num_key_value_heads"].as_u64().map(|x| x as usize) != Some(d.heads) { return Err("vision tower: grouped-query attention is not supported".into()); }
        if v["use_clipped_linears"].as_bool().unwrap_or(false) { return Err("vision tower: clipped linears are not supported".into()); }
        if v["standardize"].as_bool().unwrap_or(false) { return Err("vision tower: standardize is not supported".into()); }
        if d.heads * d.head_dim != d.hidden || d.head_dim % 64 != 0 || d.hidden % 64 != 0 || d.inter % 64 != 0 || d.pool != 3 { return Err("vision tower: unsupported geometry".into()); }
        Ok(Some(d))
    }
}

/// An image cut into 16x16 patches (bf16 values 2*(p-0.5) of the 0..1 pixels, order (py, px, channel)) with their grid positions.
pub struct Patches { pub ph: usize, pub pw: usize, pub pix: Vec<u16>, pub pos: Vec<[i32; 2]> }
impl Patches { pub fn soft_tokens(&self, pool: usize) -> usize { self.ph * self.pw / (pool * pool) } }

/// HF `get_aspect_ratio_preserving_size` of the Gemma 4 image processor.
pub fn target_size(h: usize, w: usize, patch: usize, max_patches: usize, pool: usize) -> Result<(usize, usize), String> {
    let target_px = (max_patches * patch * patch) as f64;
    let factor = (target_px / (h * w) as f64).sqrt();
    let side = pool * patch;
    let mut th = ((factor * h as f64 / side as f64).floor() as usize) * side;
    let mut tw = ((factor * w as f64 / side as f64).floor() as usize) * side;
    if th == 0 && tw == 0 { return Err("image: cannot be resized into the patch budget".into()); }
    let max_side = (max_patches / (pool * pool)) * side;
    if th == 0 { th = side; tw = ((w / h) * side).min(max_side); }
    else if tw == 0 { tw = side; th = ((h / w) * side).min(max_side); }
    Ok((th, tw))
}

pub fn preprocess(bytes: &[u8], d: &VitDims) -> Result<Patches, String> { preprocess_budget(bytes, d, d.max_soft) }

/// `preprocess` with an explicit soft-token budget (video frames use the video processor's 140 instead of the image processor's 280).
pub fn preprocess_budget(bytes: &[u8], d: &VitDims, max_soft: usize) -> Result<Patches, String> {
    let img = crate::vision::decode(bytes)?;
    let (th, tw) = target_size(img.h, img.w, d.patch, max_soft * d.pool * d.pool, d.pool)?;
    let img = if (th, tw) != (img.h, img.w) { crate::vision::resize(&img, tw, th, false) } else { img };
    let (ph, pw, p) = (th / d.patch, tw / d.patch, d.patch);
    let rescale = 0.003_921_568_6_f32;   // float32(1/255), as the reference's float32 `image *= rescale_factor`
    let mut pix = Vec::with_capacity(ph * pw * p * p * 3);
    let mut pos = Vec::with_capacity(ph * pw);
    for gy in 0..ph { for gx in 0..pw {
        pos.push([gx as i32, gy as i32]);
        for y in 0..p { for x in 0..p { for c in 0..3 {
            let v = img.px[((gy * p + y) * img.w + gx * p + x) * 3 + c] as f32 * rescale;
            pix.push(weights::mlx_quant::bf16(2.0 * (v - 0.5)));
        } } }
    } }
    Ok(Patches { ph, pw, pix, pos })
}

pub struct VitLayer<'a> {
    pub in_ln: View<'a>, pub post_attn_ln: View<'a>, pub pre_ff_ln: View<'a>, pub post_ff_ln: View<'a>,
    pub q: View<'a>, pub k: View<'a>, pub v: View<'a>, pub o: View<'a>, pub q_norm: View<'a>, pub k_norm: View<'a>,
    pub gate: View<'a>, pub up: View<'a>, pub down: View<'a>,
}
pub struct Vit<'a> {
    pub d: VitDims, pub patch_proj: View<'a>, pub pos_table: View<'a>, pub layers: Vec<VitLayer<'a>>, pub proj: QWeight<'a>,
}
impl<'a> Vit<'a> {
    /// `st` must hold the `vision_tower.*` and `embed_vision.*` tensors (bf16 ones in its aux arena).
    pub fn load(st: &'a Store, d: VitDims) -> Result<Self, String> {
        let mut layers = Vec::new();
        for i in 0..d.layers {
            let p = format!("vision_tower.encoder.layers.{i}");
            let v = |n: &str| st.view(&format!("{p}.{n}"));
            layers.push(VitLayer {
                in_ln: v("input_layernorm.weight")?, post_attn_ln: v("post_attention_layernorm.weight")?, pre_ff_ln: v("pre_feedforward_layernorm.weight")?, post_ff_ln: v("post_feedforward_layernorm.weight")?,
                q: v("self_attn.q_proj.linear.weight")?, k: v("self_attn.k_proj.linear.weight")?, v: v("self_attn.v_proj.linear.weight")?, o: v("self_attn.o_proj.linear.weight")?,
                q_norm: v("self_attn.q_norm.weight")?, k_norm: v("self_attn.k_norm.weight")?,
                gate: v("mlp.gate_proj.linear.weight")?, up: v("mlp.up_proj.linear.weight")?, down: v("mlp.down_proj.linear.weight")?,
            });
        }
        let proj = st.qweight("embed_vision.embedding_projection")?;
        if proj.k != d.hidden || proj.n != d.text_hidden { return Err("embed_vision.embedding_projection has the wrong shape".into()); }
        Ok(Self { patch_proj: st.view("vision_tower.patch_embedder.input_proj.weight")?, pos_table: st.view("vision_tower.patch_embedder.position_embedding_table")?, layers, proj, d })
    }
}

/// Activation buffers for up to `cap` patches.
pub struct VitScratch {
    pub cap: usize, pub hcap: usize, pub pix: Buffer, pub pos: Buffer, pub seg: Buffer, pub x: Buffer, pub nrm: Buffer, pub q: Buffer, pub k: Buffer, pub v: Buffer,
    pub qh: Buffer, pub kh: Buffer, pub vh: Buffer, pub attn: Buffer, pub o: Buffer, pub gate: Buffer, pub up: Buffer, pub act: Buffer, pub pooled: Buffer, pub pnrm: Buffer, pub soft: Buffer,
}
impl VitScratch {
    pub fn new(dev: &Device, d: &VitDims, cap: usize) -> Result<Self, String> {
        let r = cap.div_ceil(256) * 256;
        let hcap = r + 64;
        let a = |n: usize| dev.alloc(n * 2);
        let z = |n: usize| -> Result<Buffer, String> { let b = dev.alloc(n * 2)?; unsafe { std::ptr::write_bytes(metal_rt::contents_ptr(&b), 0, n * 2) }; Ok(b) };
        let soft_cap = r / (d.pool * d.pool) + 1;
        Ok(Self { cap, hcap, pix: z(r * d.patch * d.patch * 3)?, pos: dev.alloc(r * 8)?, seg: dev.alloc(r * 8)?, x: z(r * d.hidden)?, nrm: z(r * d.hidden)?, q: a(r * d.hidden)?, k: a(r * d.hidden)?, v: a(r * d.hidden)?,
                  qh: z(d.heads * hcap * d.head_dim)?, kh: z(d.heads * hcap * d.head_dim)?, vh: z(d.heads * hcap * d.head_dim)?, attn: z(r * d.hidden)?, o: a(r * d.hidden)?,
                  gate: z(r * d.inter)?, up: a(r * d.inter)?, act: z(r * d.inter)?, pooled: z(soft_cap.div_ceil(128) * 128 * d.hidden)?, pnrm: z(soft_cap.div_ceil(128) * 128 * d.hidden)?, soft: z(soft_cap.div_ceil(128) * 128 * d.text_hidden)? })
    }
}

fn vw(b: &Buffer) -> View<'_> { View::new(b) }

impl Vit<'_> {
    /// Encode one image; the soft tokens (bf16 [n, text_hidden]) are left in `sc.soft`. Returns n.
    pub fn encode(&self, k: &mut Kernels, p: &kernels::Pass, im: &Patches, sc: &VitScratch) -> Result<usize, String> { self.encode_upto(k, p, im, sc, self.layers.len()) }

    /// `encode` that runs only the first `nl` layers (debugging: with nl < layers the patch hidden states stay in `sc.x` and no soft tokens are made).
    pub fn encode_upto(&self, k: &mut Kernels, p: &kernels::Pass, im: &Patches, sc: &VitScratch, nl: usize) -> Result<usize, String> {
        let d = &self.d;
        let n = im.ph * im.pw;
        if n > sc.cap { return Err(format!("image has {n} patches, the scratch holds {}", sc.cap)); }
        if im.ph % d.pool != 0 || im.pw % d.pool != 0 { return Err("patch grid is not a multiple of the pooling kernel".into()); }
        unsafe {
            std::ptr::copy_nonoverlapping(im.pix.as_ptr() as *const u8, metal_rt::contents_ptr(&sc.pix), im.pix.len() * 2);
            let pos = metal_rt::contents_ptr(&sc.pos) as *mut i32;
            for (i, ps) in im.pos.iter().enumerate() { *pos.add(2 * i) = ps[0]; *pos.add(2 * i + 1) = ps[1]; }
            let seg = metal_rt::contents_ptr(&sc.seg) as *mut u32;
            for i in 0..n { *seg.add(2 * i) = 0; *seg.add(2 * i + 1) = n as u32; }
        }
        let (h, nh, hd) = (d.hidden, d.heads, d.head_dim);
        let g = AttnGeom { nh, nkv: nh, hd };
        k.gemm_bf16(p, n, h, d.patch * d.patch * 3, vw(&sc.pix), self.patch_proj, vw(&sc.x))?;
        k.vit_pos_add(p, n, h, d.pos_table, vw(&sc.x), self.pos_table, vw(&sc.pos))?;
        for l in self.layers.iter().take(nl) {
            k.rmsnorm(p, n, h, h, d.eps, vw(&sc.x), l.in_ln, vw(&sc.nrm))?;
            k.gemm_bf16(p, n, h, h, vw(&sc.nrm), l.q, vw(&sc.q))?;
            k.gemm_bf16(p, n, h, h, vw(&sc.nrm), l.k, vw(&sc.k))?;
            k.gemm_bf16(p, n, h, h, vw(&sc.nrm), l.v, vw(&sc.v))?;
            k.vit_prep(p, n, nh, hd, sc.hcap, d.eps, d.rope_base, vw(&sc.q), vw(&sc.k), vw(&sc.v), l.q_norm, l.k_norm, vw(&sc.pos), vw(&sc.qh), vw(&sc.kh), vw(&sc.vh))?;
            k.attn_bidir(p, n, g, sc.hcap, 0, vw(&sc.qh), vw(&sc.kh), vw(&sc.vh), vw(&sc.attn), vw(&sc.seg))?;
            k.gemm_bf16(p, n, h, h, vw(&sc.attn), l.o, vw(&sc.o))?;
            k.rmsnorm_add(p, n, h, d.eps, vw(&sc.x), vw(&sc.o), l.post_attn_ln, None)?;
            k.rmsnorm(p, n, h, h, d.eps, vw(&sc.x), l.pre_ff_ln, vw(&sc.nrm))?;
            k.gemm_bf16(p, n, d.inter, h, vw(&sc.nrm), l.gate, vw(&sc.gate))?;
            k.gemm_bf16(p, n, d.inter, h, vw(&sc.nrm), l.up, vw(&sc.up))?;
            k.gelu_mul(p, n * d.inter, vw(&sc.gate), vw(&sc.up), vw(&sc.act))?;
            k.gemm_bf16(p, n, h, d.inter, vw(&sc.act), l.down, vw(&sc.o))?;
            k.rmsnorm_add(p, n, h, d.eps, vw(&sc.x), vw(&sc.o), l.post_ff_ln, None)?;
        }
        if nl < self.layers.len() { return Ok(n); }
        let nsoft = n / (d.pool * d.pool);
        let root = f32::from_bits((weights::mlx_quant::bf16((h as f32).sqrt()) as u32) << 16);
        k.vit_pool(p, im.ph, im.pw, h, root, vw(&sc.x), vw(&sc.pooled))?;
        k.rmsnorm_nw(p, nsoft, h, d.eps, vw(&sc.pooled), vw(&sc.pnrm))?;
        k.qgemm_any(p, &self.proj, nsoft, vw(&sc.pnrm), vw(&sc.soft))?;
        Ok(nsoft)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn target_size_follows_the_processors_budget() {
        // 640x480 and 1037x691 within the 2520-patch budget (values checked against the reference processor)
        assert_eq!(target_size(480, 640, 16, 2520, 3).unwrap(), (672, 912));
        assert_eq!(target_size(691, 1037, 16, 2520, 3).unwrap(), (624, 960));
        // video frames use the 1260-patch budget
        assert_eq!(target_size(240, 320, 16, 1260, 3).unwrap(), (480, 624));
        // a thin strip is clamped to one pooling cell high
        let (h, w) = target_size(10, 4000, 16, 2520, 3).unwrap();
        assert_eq!(h, 48); assert!(w % 48 == 0 && w <= 840 * 48 / 3 * 3);
    }
}
