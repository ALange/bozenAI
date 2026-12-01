//! Qwen3-VL vision tower of Qwen3.8-Flash-Next (vision kernel set `kernels::qwen4_exp_vision`).
//! patch embed (Conv3d as a GEMM; the two identical temporal frames of a still image are folded into the weight) +
//! interpolated learned positions -> 27 x [LN, qkv, 2D rotary, full attention, proj, LN, GELU(tanh) MLP] -> merger
//! (LN, 2x2 shuffle, fc1, GELU(erf), fc2) -> one row of the language model's hidden size per 2x2 patch block.
use crate::vision::VImage;
use kernels::qwen4_exp_vision::VitKernels;
use kernels::View;
use metal_rt::{Buffer, Device};
use std::collections::HashMap;

pub const VH: usize = 1152;
const HEADS: usize = 16;
const HD: usize = 72;
const HDP: usize = 80;
const MLP: usize = 4304;
const DEPTH: usize = 27;
const GRID: usize = 48;   // learned position table side (2304 = 48 x 48)

pub struct Vit {
    arena: Buffer,
    off: HashMap<String, usize>,
    pub out_hidden: usize,
    /// learned position table (bf16 bits) for the CPU interpolation
    pos_table: Vec<u16>,
    pub k: VitKernels,
}

fn bf16_bits(x: f32) -> u16 { let b = x.to_bits(); ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16 }
fn bf(x: f32) -> f32 { f32::from_bits((bf16_bits(x) as u32) << 16) }
fn from_bf(b: u16) -> f32 { f32::from_bits((b as u32) << 16) }

impl Vit {
    /// Copy the vision_tower.* tensors (bf16) of the checkpoint into one aligned arena.
    pub fn load(ck: &weights::Checkpoint, dev: &Device) -> Result<Self, String> {
        let names: Vec<&String> = ck.tensors.keys().filter(|n| n.starts_with("vision_tower.")).collect();
        if names.is_empty() { return Err("this checkpoint has no vision tower".into()); }
        let mut off = HashMap::new();
        let mut total = 0usize;
        for n in &names { let t = &ck.tensors[*n]; off.insert(n.trim_start_matches("vision_tower.").to_string(), total); total += t.nbytes.div_ceil(256) * 256; }
        let arena = dev.alloc(total)?;
        let base = metal_rt::contents_ptr(&arena) as *mut u8;
        let mut pos_table = Vec::new();
        let mut out_hidden = 0;
        for n in &names {
            let t = &ck.tensors[*n];
            let key = n.trim_start_matches("vision_tower.");
            if t.dtype_str != "BF16" { return Err(format!("vision tensor {n}: dtype {} (expected BF16)", t.dtype_str)); }
            let src = ck.bytes(t);
            let dst = unsafe { base.add(off[key]) };
            if key == "patch_embed.proj.weight" {
                // [O, T, P, P, C] -> sum over T -> [O, C, P, P] (the row layout of a preprocessed patch)
                let (o, tt, p, c) = (t.shape[0], t.shape[1], t.shape[2], t.shape[4]);
                let rd = |i: usize| from_bf(u16::from_le_bytes([src[2 * i], src[2 * i + 1]]));
                for oo in 0..o { for cc in 0..c { for y in 0..p { for x in 0..p {
                    let mut s = 0f32;
                    for ti in 0..tt { s += rd((((oo * tt + ti) * p + y) * p + x) * c + cc); }
                    let v = bf16_bits(s).to_le_bytes();
                    let di = ((oo * c + cc) * p + y) * p + x;
                    unsafe { *dst.add(2 * di) = v[0]; *dst.add(2 * di + 1) = v[1]; }
                } } } }
            } else {
                unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), dst, src.len()) };
            }
            if key == "pos_embed.weight" { pos_table = src.chunks(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect(); }
            if key == "merger.linear_fc2.weight" { out_hidden = t.shape[0]; }
        }
        Ok(Self { arena, off, out_hidden, pos_table, k: VitKernels::new(dev.clone()) })
    }

    fn w(&self, name: &str) -> View<'_> { View { buf: &self.arena, offset: *self.off.get(name).unwrap_or_else(|| panic!("vision tensor {name}")) } }

    /// fast_pos_embed_interpolate (bf16 arithmetic like the reference), rows in merge-block order.
    fn pos_embed(&self, gh: usize, gw: usize, merge: usize) -> Vec<u16> {
        let lin = |n: usize| -> Vec<f32> { (0..n).map(|i| if n == 1 { 0.0 } else { i as f32 * ((GRID - 1) as f32 / (n - 1) as f32) }).collect() };
        let (hs, ws) = (lin(gh), lin(gw));
        let mut rows = vec![0u16; gh * gw * VH];
        let mut tmp = vec![0f32; VH];
        for (i, &hv) in hs.iter().enumerate() { for (j, &wv) in ws.iter().enumerate() {
            let (hf, wf) = (hv as usize, wv as usize);
            let (hc, wc) = ((hf + 1).min(GRID - 1), (wf + 1).min(GRID - 1));
            let (dh, dw) = (hv - hf as f32, wv - wf as f32);
            let idx = [hf * GRID + wf, hf * GRID + wc, hc * GRID + wf, hc * GRID + wc];
            let wts = [bf((1.0 - dh) * (1.0 - dw)), bf((1.0 - dh) * dw), bf(dh * (1.0 - dw)), bf(dh * dw)];
            for d in 0..VH {
                let mut acc = bf(from_bf(self.pos_table[idx[0] * VH + d]) * wts[0]);
                for q in 1..4 { acc = bf(acc + bf(from_bf(self.pos_table[idx[q] * VH + d]) * wts[q])); }
                tmp[d] = acc;
            }
            // merge-block order
            let (bh, mh, bw, mw) = (i / merge, i % merge, j / merge, j % merge);
            let r = ((bh * (gw / merge) + bw) * merge + mh) * merge + mw;
            for d in 0..VH { rows[r * VH + d] = bf16_bits(tmp[d]); }
        } }
        rows
    }

    /// Rotary angles [n][36] (row then column frequencies), rows in merge-block order.
    fn rope_tab(gh: usize, gw: usize, merge: usize) -> Vec<f32> {
        let inv: Vec<f32> = (0..18).map(|i| 1.0 / 10000f32.powf((2 * i) as f32 / 36.0)).collect();
        let mut t = Vec::with_capacity(gh * gw * 36);
        for bh in 0..gh / merge { for bw in 0..gw / merge { for mh in 0..merge { for mw in 0..merge {
            let (r, c) = ((bh * merge + mh) as f32, (bw * merge + mw) as f32);
            for f in &inv { t.push(r * f); }
            for f in &inv { t.push(c * f); }
        } } } }
        t
    }

    /// Encode one image -> [n_tokens, out_hidden] bf16 features in `out`. `dbg` receives (stage, buffer, rows, cols) for
    /// the test harness after patch embedding and block 0.
    pub fn forward(&mut self, dev: &Device, img: &VImage, merge: usize, out: &Buffer, mut dbg: Option<&mut dyn FnMut(&str, &Buffer, usize, usize)>) -> Result<(), String> {
        let (_, gh, gw) = img.grid;
        let n = gh * gw;
        let np = n.div_ceil(64) * 64;
        let a = |x: usize| dev.alloc(x * 2);
        let px: Vec<u16> = img.patches.iter().map(|&v| bf16_bits(v)).collect();
        let xin = dev.buffer_from_bytes(unsafe { std::slice::from_raw_parts(px.as_ptr() as *const u8, px.len() * 2) })?;
        let pos = self.pos_embed(gh, gw, merge);
        let posb = dev.buffer_from_bytes(unsafe { std::slice::from_raw_parts(pos.as_ptr() as *const u8, pos.len() * 2) })?;
        let tab = Self::rope_tab(gh, gw, merge);
        let tabb = dev.buffer_from_bytes(unsafe { std::slice::from_raw_parts(tab.as_ptr() as *const u8, tab.len() * 4) })?;
        let (x, y, ln, big) = (a(np * VH)?, a(np * VH)?, a(np * VH)?, a(np * MLP.max(3 * VH))?);
        let acc = dev.alloc(np * MLP.max(3 * VH) * 4)?;   // fp32 GEMM output (bias epilogue rounds once)
        let _ = &y;
        let (q, kk, vv, att) = (a(HEADS * np * HDP)?, a(HEADS * np * HDP)?, a(HEADS * np * HDP)?, a(np * VH)?);
        fn v(b: &Buffer) -> View<'_> { View::new(b) }
        let Self { arena, off, k, out_hidden, .. } = self;
        let out_hidden = *out_hidden;
        let w = |_: &(), name: &str| View { buf: &*arena, offset: *off.get(name).unwrap_or_else(|| panic!("vision tensor {name}")) };
        let me = ();
        let p = k.begin()?;
        let cin = 3 * img.patches.len() / (3 * n);
        k.gemm(&p, n, VH, cin, v(&xin), w(&me, "patch_embed.proj.weight"), v(&acc))?;
        k.bias_act(&p, n, VH, v(&acc), w(&me, "patch_embed.proj.bias"), 0, Some(v(&posb)), v(&x))?;
        p.finish()?;
        if let Some(f) = dbg.as_deref_mut() { f("patch_embed", &x, n, VH); }
        for b in 0..DEPTH {
            let pre = format!("blocks.{b}");
            let p = k.begin()?;
            k.layernorm(&p, n, VH, 1e-6, v(&x), w(&me, &format!("{pre}.norm1.weight")), w(&me, &format!("{pre}.norm1.bias")), v(&ln))?;
            k.gemm(&p, n, 3 * VH, VH, v(&ln), w(&me, &format!("{pre}.attn.qkv.weight")), v(&acc))?;
            k.bias_act(&p, n, 3 * VH, v(&acc), w(&me, &format!("{pre}.attn.qkv.bias")), 0, None, v(&big))?;
            k.rope_split(&p, n, v(&big), v(&tabb), v(&q), v(&kk), v(&vv))?;
            k.flash(&p, n, v(&q), v(&kk), v(&vv), v(&att))?;
            k.gemm(&p, n, VH, VH, v(&att), w(&me, &format!("{pre}.attn.proj.weight")), v(&acc))?;
            k.bias_act(&p, n, VH, v(&acc), w(&me, &format!("{pre}.attn.proj.bias")), 0, Some(v(&x)), v(&x))?;
            k.layernorm(&p, n, VH, 1e-6, v(&x), w(&me, &format!("{pre}.norm2.weight")), w(&me, &format!("{pre}.norm2.bias")), v(&ln))?;
            k.gemm(&p, n, MLP, VH, v(&ln), w(&me, &format!("{pre}.mlp.linear_fc1.weight")), v(&acc))?;
            k.bias_act(&p, n, MLP, v(&acc), w(&me, &format!("{pre}.mlp.linear_fc1.bias")), 1, None, v(&big))?;
            k.gemm(&p, n, VH, MLP, v(&big), w(&me, &format!("{pre}.mlp.linear_fc2.weight")), v(&acc))?;
            k.bias_act(&p, n, VH, v(&acc), w(&me, &format!("{pre}.mlp.linear_fc2.bias")), 0, Some(v(&x)), v(&x))?;
            p.finish()?;
            if b == 0 { if let Some(f) = dbg.as_deref_mut() { f("block0", &x, n, VH); } }
        }
        if let Some(f) = dbg.as_deref_mut() { f("pre_merger", &x, n, VH); }
        // merger: LN over 1152, then rows of 4 consecutive patches (one 2x2 block) form one 4608 vector
        let nt = n / (merge * merge);
        let mdim = VH * merge * merge;
        let p = k.begin()?;
        k.layernorm(&p, n, VH, 1e-6, v(&x), w(&me, "merger.norm.weight"), w(&me, "merger.norm.bias"), v(&ln))?;
        k.gemm(&p, nt, mdim, mdim, v(&ln), w(&me, "merger.linear_fc1.weight"), v(&acc))?;
        k.bias_act(&p, nt, mdim, v(&acc), w(&me, "merger.linear_fc1.bias"), 2, None, v(&big))?;
        k.gemm(&p, nt, out_hidden, mdim, v(&big), w(&me, "merger.linear_fc2.weight"), v(&acc))?;
        k.bias_act(&p, nt, out_hidden, v(&acc), w(&me, "merger.linear_fc2.bias"), 0, None, v(out))?;
        p.finish()?;
        Ok(())
    }
}
