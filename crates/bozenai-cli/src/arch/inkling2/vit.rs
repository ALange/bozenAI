//! Inkling 2 vision tower (`vision_tower.*`, kernel set `kernels::inkling2_vision`), after mlx_vlm's
//! `models/inkling2/vision.py`:
//! 20x20 patches (linear, no bias) + the learned 32x32 position grid resized bilinearly (align_corners=False, fp32) to the
//! image's patch grid, a CLS token (class + cls position embedding) in front, pre-LayerNorm, 23 x [LN, q/k/v, 2D rotary
//! on interleaved pairs (column then row frequencies, positions + 1, CLS at 0), full attention, out-proj, layer scale,
//! LN, GELU(erf) MLP, layer scale], then the CLS row is dropped, every 2x2 patch block (4 consecutive rows) becomes one
//! 4096 vector -> proj_in -> GELU(erf) -> proj_out (no biases) = one 2304 row per image token.
use crate::vision::VImage;
use kernels::inkling2_vision::VitKernels;
use kernels::View;
use metal_rt::{Buffer, Device};
use std::collections::HashMap;

pub const VH: usize = 1024;
const HEADS: usize = 16;
const HD: usize = 64;
const MLP: usize = 4096;
const DEPTH: usize = 23;
const GRID: usize = 32;
const MERGE: usize = 2;
const EPS: f32 = 1e-5;
const THETA: f32 = 10000.0;

pub struct Vit {
    arena: Buffer,
    off: HashMap<String, usize>,
    pub out_hidden: usize,
    /// learned position grid [32 * 32][1024] (bf16 bits) and the CLS row (class + cls position, bf16 bits)
    pos_table: Vec<u16>,
    cls: Vec<u16>,
    pub k: VitKernels,
}

fn bf16_bits(x: f32) -> u16 { let b = x.to_bits(); ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16 }
fn from_bf(b: u16) -> f32 { f32::from_bits((b as u32) << 16) }

impl Vit {
    pub fn available(ck: &weights::Checkpoint) -> bool { ck.tensors.contains_key("vision_tower.proj_out.weight") }

    pub fn load(ck: &weights::Checkpoint, dev: &Device) -> Result<Self, String> {
        let names: Vec<&String> = ck.tensors.keys().filter(|n| n.starts_with("vision_tower.")).collect();
        if names.is_empty() { return Err("this checkpoint has no vision tower".into()); }
        let key = |n: &str| n.trim_start_matches("vision_tower.").to_string();
        let mut off = HashMap::new();
        let mut total = 0usize;
        for n in &names { off.insert(key(n), total); total += ck.tensors[*n].nbytes.div_ceil(256) * 256; }
        // fused q|k|v weight [3 * 1024][1024] and bias per layer
        for l in 0..DEPTH {
            off.insert(format!("backbone.layers.{l}.qkv.weight"), total); total += 3 * VH * VH * 2;
            off.insert(format!("backbone.layers.{l}.qkv.bias"), total); total += (3 * VH * 2).div_ceil(256) * 256;
        }
        let arena = dev.alloc(total)?;
        let base = metal_rt::contents_ptr(&arena) as *mut u8;
        let raw = |n: &str| -> Result<&[u8], String> { Ok(ck.bytes(ck.tensors.get(&format!("vision_tower.{n}")).ok_or(format!("missing vision_tower.{n}"))?)) };
        for n in &names {
            let t = &ck.tensors[*n];
            if t.dtype_str != "BF16" { return Err(format!("vision tensor {n}: dtype {} (expected BF16)", t.dtype_str)); }
            let src = ck.bytes(t);
            unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), base.add(off[&key(n)]), src.len()) };
        }
        for l in 0..DEPTH {
            let pre = format!("backbone.layers.{l}.self_attn");
            for (i, m) in ["q_proj", "k_proj", "v_proj"].iter().enumerate() {
                let w = raw(&format!("{pre}.{m}.weight"))?;
                let b = raw(&format!("{pre}.{m}.bias"))?;
                unsafe {
                    std::ptr::copy_nonoverlapping(w.as_ptr(), base.add(off[&format!("backbone.layers.{l}.qkv.weight")] + i * VH * VH * 2), w.len());
                    std::ptr::copy_nonoverlapping(b.as_ptr(), base.add(off[&format!("backbone.layers.{l}.qkv.bias")] + i * VH * 2), b.len());
                }
            }
        }
        let bits = |b: &[u8]| -> Vec<u16> { b.chunks(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect() };
        let pos_table = bits(raw("backbone.embeddings.position_embedding")?);
        let (ce, cp) = (bits(raw("backbone.embeddings.class_embedding")?), bits(raw("backbone.embeddings.cls_position_embedding")?));
        let cls = ce.iter().zip(&cp).map(|(a, b)| bf16_bits(from_bf(*a) + from_bf(*b))).collect();
        let out_hidden = ck.tensors["vision_tower.proj_out.weight"].shape[0];
        Ok(Self { arena, off, out_hidden, pos_table, cls, k: VitKernels::new(dev.clone()) })
    }

    /// Position grid resized to (2 rows, 2 cols) like F.interpolate(bilinear, align_corners=False) in fp32, then bf16;
    /// rows in token order (block raster, then its 2x2 sub-patches).
    fn pos_embed(&self, rows: usize, cols: usize) -> Vec<u16> {
        let (oh, ow) = (rows * MERGE, cols * MERGE);
        let taps = |inp: usize, out: usize| -> Vec<(usize, usize, f32)> {
            let scale = inp as f32 / out as f32;
            (0..out).map(|i| {
                let src = ((i as f32 + 0.5) * scale - 0.5).max(0.0);
                let b = src.floor();
                let f = src - b;
                let i0 = (b as usize).min(inp - 1);
                (i0, (i0 + 1).min(inp - 1), f)
            }).collect()
        };
        let (ty, tx) = (taps(GRID, oh), taps(GRID, ow));
        let p = |r: usize, c: usize, d: usize| from_bf(self.pos_table[(r * GRID + c) * VH + d]);
        let mut out = vec![0u16; oh * ow * VH];
        // separable: rows first, then columns
        let mut tmp = vec![0f32; oh * GRID * VH];
        for (y, &(a, b, f)) in ty.iter().enumerate() { for c in 0..GRID { for d in 0..VH {
            tmp[(y * GRID + c) * VH + d] = p(a, c, d) * (1.0 - f) + p(b, c, d) * f;
        } } }
        for y in 0..oh { for (x, &(a, b, f)) in tx.iter().enumerate() {
            let (r, m1, c, m2) = (y / MERGE, y % MERGE, x / MERGE, x % MERGE);
            let tok = ((r * cols + c) * MERGE + m1) * MERGE + m2;
            for d in 0..VH {
                let v = tmp[(y * GRID + a) * VH + d] * (1.0 - f) + tmp[(y * GRID + b) * VH + d] * f;
                out[tok * VH + d] = bf16_bits(v);
            }
        } }
        out
    }

    /// Rotary angles [1 + n][32]: CLS at position (0, 0), patches at (column + 1, row + 1) of the patch grid.
    fn rope_tab(rows: usize, cols: usize) -> Vec<f32> {
        let inv: Vec<f32> = (0..16).map(|i| THETA.powf(-((2 * i) as f32) / 32.0)).collect();
        let mut t = vec![0f32; 32];
        for r in 0..rows { for c in 0..cols { for m1 in 0..MERGE { for m2 in 0..MERGE {
            let (yy, xx) = ((r * MERGE + m1 + 1) as f32, (c * MERGE + m2 + 1) as f32);
            for f in &inv { t.push(xx * f); }
            for f in &inv { t.push(yy * f); }
        } } } }
        t
    }

    /// Encode one image -> [n_tokens][out_hidden] bf16 in `out`. `dbg` gets (stage, buffer, rows, cols).
    pub fn forward(&mut self, dev: &Device, img: &VImage, out: &Buffer, mut dbg: Option<&mut dyn FnMut(&str, &Buffer, usize, usize)>) -> Result<(), String> {
        let (_, rows, cols) = img.grid;
        let cells = rows * cols;
        let npatch = cells * MERGE * MERGE;
        let n = npatch + 1;                       // + CLS
        let np = n.div_ceil(64) * 64 + 64;
        let cin = img.patches.len() / npatch;     // 3 * 20 * 20
        let a = |x: usize| dev.alloc(x * 2);
        let px: Vec<u16> = img.patches.iter().map(|&v| bf16_bits(v)).collect();
        let xin = dev.buffer_from_bytes(unsafe { std::slice::from_raw_parts(px.as_ptr() as *const u8, px.len() * 2) })?;
        let pos = self.pos_embed(rows, cols);
        let posb = dev.buffer_from_bytes(unsafe { std::slice::from_raw_parts(pos.as_ptr() as *const u8, pos.len() * 2) })?;
        let tab = Self::rope_tab(rows, cols);
        let tabb = dev.buffer_from_bytes(unsafe { std::slice::from_raw_parts(tab.as_ptr() as *const u8, tab.len() * 4) })?;
        let (x, h, ln, big) = (a(np * VH)?, a(np * VH)?, a(np * VH)?, a(np * MLP.max(3 * VH))?);
        let acc = dev.alloc(np * MLP.max(3 * VH) * 4)?;
        let (q, kk, vv, att) = (a(HEADS * np * HD)?, a(HEADS * np * HD)?, a(HEADS * np * HD)?, a(np * VH)?);
        // CLS row first (bf16(class + cls position)), patches after it
        unsafe { std::ptr::copy_nonoverlapping(self.cls.as_ptr() as *const u8, metal_rt::contents_ptr(&x), VH * 2) };
        fn v(b: &Buffer) -> View<'_> { View::new(b) }
        fn row1(b: &Buffer) -> View<'_> { View { buf: b, offset: VH * 2 } }
        let Self { arena, off, k, out_hidden, .. } = self;
        let out_hidden = *out_hidden;
        let w = |name: &str| View { buf: &*arena, offset: *off.get(name).unwrap_or_else(|| panic!("vision tensor {name}")) };
        let p = k.begin()?;
        k.gemm(&p, npatch, VH, cin, v(&xin), w("backbone.embeddings.patch_embedding.weight"), v(&acc))?;
        k.bias_act(&p, npatch, VH, v(&acc), None, 0, None, Some(v(&posb)), row1(&x))?;
        k.layernorm(&p, n, VH, EPS, v(&x), w("backbone.ln_pre.weight"), w("backbone.ln_pre.bias"), v(&h))?;
        p.finish()?;
        if let Some(f) = dbg.as_deref_mut() { f("embed", &h, n, VH); }
        for l in 0..DEPTH {
            let pre = format!("backbone.layers.{l}");
            let p = k.begin()?;
            k.layernorm(&p, n, VH, EPS, v(&h), w(&format!("{pre}.ln_1.weight")), w(&format!("{pre}.ln_1.bias")), v(&ln))?;
            k.gemm(&p, n, 3 * VH, VH, v(&ln), w(&format!("{pre}.qkv.weight")), v(&acc))?;
            k.bias_act(&p, n, 3 * VH, v(&acc), Some(w(&format!("{pre}.qkv.bias"))), 0, None, None, v(&big))?;
            k.rope_split(&p, n, v(&big), v(&tabb), v(&q), v(&kk), v(&vv))?;
            k.flash(&p, n, v(&q), v(&kk), v(&vv), v(&att))?;
            k.gemm(&p, n, VH, VH, v(&att), w(&format!("{pre}.self_attn.out_proj.weight")), v(&acc))?;
            k.bias_act(&p, n, VH, v(&acc), Some(w(&format!("{pre}.self_attn.out_proj.bias"))), 0, Some(w(&format!("{pre}.ls_1.gamma"))), Some(v(&h)), v(&h))?;
            k.layernorm(&p, n, VH, EPS, v(&h), w(&format!("{pre}.ln_2.weight")), w(&format!("{pre}.ln_2.bias")), v(&ln))?;
            k.gemm(&p, n, MLP, VH, v(&ln), w(&format!("{pre}.mlp.c_fc.weight")), v(&acc))?;
            k.bias_act(&p, n, MLP, v(&acc), Some(w(&format!("{pre}.mlp.c_fc.bias"))), 2, None, None, v(&big))?;
            k.gemm(&p, n, VH, MLP, v(&big), w(&format!("{pre}.mlp.c_proj.weight")), v(&acc))?;
            k.bias_act(&p, n, VH, v(&acc), Some(w(&format!("{pre}.mlp.c_proj.bias"))), 0, Some(w(&format!("{pre}.ls_2.gamma"))), Some(v(&h)), v(&h))?;
            p.finish()?;
            if l == 0 { if let Some(f) = dbg.as_deref_mut() { f("layer0", &h, n, VH); } }
        }
        if let Some(f) = dbg.as_deref_mut() { f("pre_proj", &h, n, VH); }
        // drop CLS; each 2x2 block = 4 consecutive rows = one 4096 vector
        let md = VH * MERGE * MERGE;
        let p = k.begin()?;
        k.gemm(&p, cells, md, md, row1(&h), w("proj_in.weight"), v(&acc))?;
        k.bias_act(&p, cells, md, v(&acc), None, 2, None, None, v(&big))?;
        k.gemm(&p, cells, out_hidden, md, v(&big), w("proj_out.weight"), v(&acc))?;
        k.bias_act(&p, cells, out_hidden, v(&acc), None, 0, None, None, v(out))?;
        p.finish()?;
        let _ = &x;
        Ok(())
    }
}
