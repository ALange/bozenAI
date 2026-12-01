//! Image input for vision-language checkpoints (model-agnostic part): decoding, Qwen-VL preprocessing, M-RoPE positions.
//!
//! - decode: macOS ImageIO (PNG / JPEG / WebP / GIF / HEIC / TIFF ...), EXIF orientation applied, RGB8.
//! - resize: an exact port of PIL's 8-bit resampler (ImagingResample: separable, fixed-point coefficients), so pixel
//!   values match the reference processor (oMLX / mlx_vlm use PIL): LANCZOS for the 2048-pixel pre-scale (oMLX), BICUBIC
//!   for `smart_resize`.
//! - patches: rows in merge-block order (gh/2, gw/2, 2, 2), each row C x P x P of ONE temporal frame (both frames of a
//!   still image are identical; the patch-embedding weight is summed over T at load).
use std::ffi::c_void;

/// Preprocessed image ready for the vision tower.
pub struct VImage {
    /// [n_patches][3 * patch * patch] fp32, normalized
    pub patches: Vec<f32>,
    /// (t, h, w) in patches
    pub grid: (usize, usize, usize),
    /// tokens after the 2x2 merge
    pub n_tokens: usize,
    /// content hash (prefix cache / feature cache key)
    pub hash: u64,
}

pub struct VisionCfg { pub patch: usize, pub merge: usize, pub temporal: usize, pub min_pixels: usize, pub max_pixels: usize,
                       pub mean: [f32; 3], pub std: [f32; 3], pub max_side: usize,
                       /// Inkling 2's processor: no resize, padding to (patch * merge)-px blocks, one token per block
                       pub inkling: bool }
impl Default for VisionCfg {
    fn default() -> Self { Self { patch: 16, merge: 2, temporal: 2, min_pixels: 65536, max_pixels: 16777216, mean: [0.5; 3], std: [0.5; 3], max_side: 2048, inkling: false } }
}
/// Inkling 2's image placeholder (the chat template renders each image as its own `<|content_image|>` message).
pub const INKLING_IMAGE_TEXT: &str = "<|content_image|><|unused_200054|>";
impl VisionCfg {
    /// The text the prompt carries for one image (expanded to one placeholder per image token before encoding).
    pub fn image_text(&self) -> &'static str { if self.inkling { INKLING_IMAGE_TEXT } else { QWEN_IMAGE_TEXT } }
    /// From the checkpoint's preprocessor_config.json (size.shortest_edge / longest_edge = min / max pixels, as oMLX reads it).
    pub fn load(model: &std::path::Path) -> Self {
        let mut c = Self::default();
        // Inkling 2: processor_config.json { image_processor: { Inkling2ImageProcessor, size 40 x 40, mean / std } }
        if let Some(j) = std::fs::read_to_string(model.join("processor_config.json")).ok().and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok()) {
            let ip = &j["image_processor"];
            if ip["image_processor_type"].as_str() == Some("Inkling2ImageProcessor") {
                c.inkling = true;
                let block = ip["size"]["height"].as_u64().unwrap_or(40) as usize;
                let vc = std::fs::read_to_string(model.join("config.json")).ok().and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok());
                c.merge = vc.as_ref().and_then(|v| v["vision_config"]["adapter_merge_size"].as_u64()).unwrap_or(2) as usize;
                c.patch = block / c.merge;
                for (dst, key) in [(&mut c.mean, "image_mean"), (&mut c.std, "image_std")] {
                    if let Some(a) = ip[key].as_array() { for (i, v) in a.iter().take(3).enumerate() { dst[i] = v.as_f64().unwrap_or(0.5) as f32; } }
                }
                return c;
            }
        }
        let Ok(t) = std::fs::read_to_string(model.join("preprocessor_config.json")) else { return c };
        let Ok(j) = serde_json::from_str::<serde_json::Value>(&t) else { return c };
        let u = |v: &serde_json::Value| v.as_u64().map(|x| x as usize);
        if let Some(x) = u(&j["patch_size"]) { c.patch = x; }
        if let Some(x) = u(&j["merge_size"]) { c.merge = x; }
        if let Some(x) = u(&j["temporal_patch_size"]) { c.temporal = x; }
        if let Some(x) = u(&j["size"]["shortest_edge"]) { c.min_pixels = x; }
        if let Some(x) = u(&j["size"]["longest_edge"]) { c.max_pixels = x; }
        if let Some(x) = u(&j["min_pixels"]) { c.min_pixels = x; }
        if let Some(x) = u(&j["max_pixels"]) { c.max_pixels = x; }
        for (dst, key) in [(&mut c.mean, "image_mean"), (&mut c.std, "image_std")] {
            if let Some(a) = j[key].as_array() { for (i, v) in a.iter().take(3).enumerate() { dst[i] = v.as_f64().unwrap_or(0.5) as f32; } }
        }
        c
    }
}

// ---------------------------------------------------------------------------------------------------------------- decode
#[allow(non_upper_case_globals)]
#[link(name = "CoreFoundation", kind = "framework")]
#[link(name = "CoreGraphics", kind = "framework")]
#[link(name = "ImageIO", kind = "framework")]
unsafe extern "C" {
    fn CFDataCreate(alloc: *const c_void, bytes: *const u8, len: isize) -> *const c_void;
    fn CFRelease(cf: *const c_void);
    fn CFNumberCreate(alloc: *const c_void, the_type: isize, value: *const c_void) -> *const c_void;
    fn CFDictionaryCreate(alloc: *const c_void, keys: *const *const c_void, values: *const *const c_void, n: isize, kcb: *const c_void, vcb: *const c_void) -> *const c_void;
    static kCFTypeDictionaryKeyCallBacks: u8;
    static kCFTypeDictionaryValueCallBacks: u8;
    static kCFBooleanTrue: *const c_void;
    fn CGImageSourceCreateWithData(data: *const c_void, options: *const c_void) -> *const c_void;
    fn CGImageSourceGetCount(src: *const c_void) -> usize;
    fn CGImageSourceCreateImageAtIndex(src: *const c_void, idx: usize, options: *const c_void) -> *const c_void;
    fn CGImageSourceCreateThumbnailAtIndex(src: *const c_void, idx: usize, options: *const c_void) -> *const c_void;
    static kCGImageSourceCreateThumbnailFromImageAlways: *const c_void;
    static kCGImageSourceCreateThumbnailWithTransform: *const c_void;
    static kCGImageSourceThumbnailMaxPixelSize: *const c_void;
    fn CGImageGetWidth(img: *const c_void) -> usize;
    fn CGImageGetHeight(img: *const c_void) -> usize;
    fn CGImageGetColorSpace(img: *const c_void) -> *const c_void;
    fn CGColorSpaceGetModel(cs: *const c_void) -> i32;
    fn CGColorSpaceCreateDeviceRGB() -> *const c_void;
    fn CGImageRelease(img: *const c_void);
    fn CGColorSpaceRelease(cs: *const c_void);
    fn CGBitmapContextCreate(data: *mut c_void, w: usize, h: usize, bpc: usize, bpr: usize, cs: *const c_void, info: u32) -> *const c_void;
    fn CGContextDrawImage(ctx: *const c_void, rect: CGRect, img: *const c_void);
    fn CGContextRelease(ctx: *const c_void);
}
#[repr(C)] #[derive(Clone, Copy)] struct CGPoint { x: f64, y: f64 }
#[repr(C)] #[derive(Clone, Copy)] struct CGSize { w: f64, h: f64 }
#[repr(C)] #[derive(Clone, Copy)] struct CGRect { o: CGPoint, s: CGSize }

/// RGB8 image, rows top to bottom.
pub struct Rgb { pub w: usize, pub h: usize, pub px: Vec<u8> }

/// Decode any ImageIO-supported format; EXIF orientation applied (like PIL's exif_transpose in oMLX).
pub fn decode(bytes: &[u8]) -> Result<Rgb, String> {
    unsafe {
        let data = CFDataCreate(std::ptr::null(), bytes.as_ptr(), bytes.len() as isize);
        if data.is_null() { return Err("image: CFDataCreate failed".into()); }
        let src = CGImageSourceCreateWithData(data, std::ptr::null());
        CFRelease(data);
        if src.is_null() || CGImageSourceGetCount(src) == 0 { if !src.is_null() { CFRelease(src); } return Err("image: unsupported or corrupt image data".into()); }
        let raw = CGImageSourceCreateImageAtIndex(src, 0, std::ptr::null());
        if raw.is_null() { CFRelease(src); return Err("image: cannot decode".into()); }
        let side = CGImageGetWidth(raw).max(CGImageGetHeight(raw)) as i64;
        CGImageRelease(raw);
        // full-size "thumbnail" = the decoded image with its EXIF orientation applied
        let num = CFNumberCreate(std::ptr::null(), 4 /* kCFNumberSInt64Type */, &side as *const i64 as *const c_void);
        let keys = [kCGImageSourceCreateThumbnailFromImageAlways, kCGImageSourceCreateThumbnailWithTransform, kCGImageSourceThumbnailMaxPixelSize];
        let vals = [kCFBooleanTrue, kCFBooleanTrue, num];
        let opts = CFDictionaryCreate(std::ptr::null(), keys.as_ptr(), vals.as_ptr(), 3, &kCFTypeDictionaryKeyCallBacks as *const u8 as *const c_void, &kCFTypeDictionaryValueCallBacks as *const u8 as *const c_void);
        let img = CGImageSourceCreateThumbnailAtIndex(src, 0, opts);
        CFRelease(opts); CFRelease(num); CFRelease(src);
        if img.is_null() { return Err("image: cannot decode".into()); }
        let (w, h) = (CGImageGetWidth(img), CGImageGetHeight(img));
        // draw in the image's own RGB color space (no color management, like PIL); other models -> device RGB
        let ics = CGImageGetColorSpace(img);
        let own = !ics.is_null() && CGColorSpaceGetModel(ics) == 1;
        let cs = if own { ics } else { CGColorSpaceCreateDeviceRGB() };
        let mut rgba = vec![0u8; w * h * 4];
        let ctx = CGBitmapContextCreate(rgba.as_mut_ptr() as *mut c_void, w, h, 8, w * 4, cs, 5 /* kCGImageAlphaNoneSkipLast */);
        if !own { CGColorSpaceRelease(cs); }
        if ctx.is_null() { CGImageRelease(img); return Err("image: cannot create bitmap context".into()); }
        CGContextDrawImage(ctx, CGRect { o: CGPoint { x: 0.0, y: 0.0 }, s: CGSize { w: w as f64, h: h as f64 } }, img);
        CGContextRelease(ctx); CGImageRelease(img);
        let mut px = vec![0u8; w * h * 3];
        for i in 0..w * h { px[i * 3..i * 3 + 3].copy_from_slice(&rgba[i * 4..i * 4 + 3]); }
        Ok(Rgb { w, h, px })
    }
}

/// `data:image/...;base64,....` -> bytes (only data URIs are accepted, like oMLX).
pub fn data_uri(url: &str) -> Result<Vec<u8>, String> {
    let rest = url.strip_prefix("data:").ok_or("image_url must be a data: URI (base64); remote URLs and files are not fetched")?;
    let (meta, payload) = rest.split_once(',').ok_or("malformed data URI")?;
    if !meta.ends_with(";base64") { return Err("data URI must be base64-encoded".into()); }
    base64(payload)
}

pub fn base64(s: &str) -> Result<Vec<u8>, String> {
    let mut map = [255u8; 256];
    for (i, c) in b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/".iter().enumerate() { map[*c as usize] = i as u8; }
    map[b'-' as usize] = 62; map[b'_' as usize] = 63;   // url-safe variant
    let mut out = Vec::with_capacity(s.len() * 3 / 4);
    let (mut acc, mut n) = (0u32, 0u32);
    for &c in s.as_bytes() {
        if c == b'=' { break; }
        if c.is_ascii_whitespace() { continue; }
        let v = map[c as usize];
        if v == 255 { return Err("invalid base64".into()); }
        acc = (acc << 6) | v as u32; n += 6;
        if n >= 8 { n -= 8; out.push((acc >> n) as u8); }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------------------------------------- PIL resample
const PREC: u32 = 22;   // PIL PRECISION_BITS = 32 - 8 - 2

fn bicubic(x: f64) -> f64 {
    let a = -0.5; let x = x.abs();
    if x < 1.0 { ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0 } else if x < 2.0 { (((x - 5.0) * x + 8.0) * x - 4.0) * a } else { 0.0 }
}
fn sinc(x: f64) -> f64 { if x == 0.0 { 1.0 } else { let x = x * std::f64::consts::PI; x.sin() / x } }
fn lanczos(x: f64) -> f64 { if (-3.0..3.0).contains(&x) { sinc(x) * sinc(x / 3.0) } else { 0.0 } }

/// PIL precompute_coeffs + normalize_coeffs_8bpc: per output pixel (xmin, fixed-point weights).
fn coeffs(in_size: usize, out_size: usize, filter: fn(f64) -> f64, support: f64) -> Vec<(usize, Vec<i32>)> {
    let scale = in_size as f64 / out_size as f64;
    let filterscale = scale.max(1.0);
    let support = support * filterscale;
    let ss = 1.0 / filterscale;
    (0..out_size).map(|xx| {
        let center = (xx as f64 + 0.5) * scale;
        let xmin = ((center - support + 0.5) as i64).max(0) as usize;
        let xmax = ((center + support + 0.5) as i64).min(in_size as i64) as usize;
        let mut k: Vec<f64> = (xmin..xmax).map(|x| filter((x as f64 - center + 0.5) * ss)).collect();
        let ww: f64 = k.iter().sum();
        if ww != 0.0 { for v in &mut k { *v /= ww; } }
        let kk = k.iter().map(|&v| (v * (1u32 << PREC) as f64 + if v < 0.0 { -0.5 } else { 0.5 }) as i32).collect();
        (xmin, kk)
    }).collect()
}
fn clip8(v: i64) -> u8 { (v >> PREC).clamp(0, 255) as u8 }

/// PIL Image.resize((w, h), filter) on an RGB8 image (horizontal pass, then vertical, 8-bit intermediate).
pub fn resize(img: &Rgb, w: usize, h: usize, lanczos_filter: bool) -> Rgb {
    let (f, sup): (fn(f64) -> f64, f64) = if lanczos_filter { (lanczos, 3.0) } else { (bicubic, 2.0) };
    let mut cur = Rgb { w: img.w, h: img.h, px: img.px.clone() };
    if w != cur.w {
        let cs = coeffs(cur.w, w, f, sup);
        let mut out = vec![0u8; w * cur.h * 3];
        for y in 0..cur.h { for (xx, (xmin, k)) in cs.iter().enumerate() { for c in 0..3 {
            let mut ss: i64 = 1 << (PREC - 1);
            for (i, &kv) in k.iter().enumerate() { ss += cur.px[(y * cur.w + xmin + i) * 3 + c] as i64 * kv as i64; }
            out[(y * w + xx) * 3 + c] = clip8(ss);
        } } }
        cur = Rgb { w, h: cur.h, px: out };
    }
    if h != cur.h {
        let cs = coeffs(cur.h, h, f, sup);
        let mut out = vec![0u8; cur.w * h * 3];
        for (yy, (ymin, k)) in cs.iter().enumerate() { for x in 0..cur.w { for c in 0..3 {
            let mut ss: i64 = 1 << (PREC - 1);
            for (i, &kv) in k.iter().enumerate() { ss += cur.px[((ymin + i) * cur.w + x) * 3 + c] as i64 * kv as i64; }
            out[(yy * cur.w + x) * 3 + c] = clip8(ss);
        } } }
        cur = Rgb { w: cur.w, h, px: out };
    }
    cur
}

/// HF qwen2_vl smart_resize (factor = patch * merge).
pub fn smart_resize(h: usize, w: usize, factor: usize, min_px: usize, max_px: usize) -> Result<(usize, usize), String> {
    let (hf, wf, f) = (h as f64, w as f64, factor as f64);
    if hf.max(wf) / hf.min(wf) > 200.0 { return Err("image aspect ratio must be below 200".into()); }
    let round = |x: f64| { let r = x.round(); if (x - x.trunc() - 0.5).abs() < 1e-12 && (x.trunc() as i64) % 2 == 0 { x.trunc() } else { r } }; // Python round (banker's)
    let (mut hb, mut wb) = ((round(hf / f) * f) as usize, (round(wf / f) * f) as usize);
    if hb * wb > max_px {
        let beta = ((hf * wf) / max_px as f64).sqrt();
        hb = factor.max(((hf / beta / f).floor() * f) as usize);
        wb = factor.max(((wf / beta / f).floor() * f) as usize);
    } else if hb * wb < min_px {
        let beta = (min_px as f64 / (hf * wf)).sqrt();
        hb = ((hf * beta / f).ceil() * f) as usize;
        wb = ((wf * beta / f).ceil() * f) as usize;
    }
    Ok((hb, wb))
}

/// Full preprocessing of one encoded image.
pub fn preprocess(bytes: &[u8], cfg: &VisionCfg) -> Result<VImage, String> {
    let mut img = decode(bytes)?;
    // oMLX caps the longest side before the processor (LANCZOS, aspect kept, PIL thumbnail-style rounding)
    if img.w.max(img.h) > cfg.max_side {
        let s = cfg.max_side as f64 / img.w.max(img.h) as f64;
        let (nw, nh) = (((img.w as f64 * s).round() as usize).max(1), ((img.h as f64 * s).round() as usize).max(1));
        img = resize(&img, nw, nh, true);
    }
    preprocess_rgb(&img, cfg, hash_bytes(bytes))
}

pub fn preprocess_rgb(img: &Rgb, cfg: &VisionCfg, hash: u64) -> Result<VImage, String> {
    if cfg.inkling { return Ok(preprocess_inkling(img, cfg, hash)); }
    let factor = cfg.patch * cfg.merge;
    let (rh, rw) = smart_resize(img.h, img.w, factor, cfg.min_pixels, cfg.max_pixels)?;
    let r = if rh != img.h || rw != img.w { resize(img, rw, rh, false) } else { Rgb { w: img.w, h: img.h, px: img.px.clone() } };
    let (ps, ms) = (cfg.patch, cfg.merge);
    let (gh, gw) = (rh / ps, rw / ps);
    let resc = 1.0f32 / 255.0;
    let norm = |v: u8, c: usize| ((v as f32 * resc) - cfg.mean[c]) / cfg.std[c];
    let row = 3 * ps * ps;
    let mut patches = vec![0f32; gh * gw * row];
    let mut n = 0usize;
    for bh in 0..gh / ms { for bw in 0..gw / ms { for mh in 0..ms { for mw in 0..ms {
        let (py0, px0) = ((bh * ms + mh) * ps, (bw * ms + mw) * ps);
        let dst = &mut patches[n * row..(n + 1) * row];
        for c in 0..3 { for y in 0..ps { for x in 0..ps {
            dst[(c * ps + y) * ps + x] = norm(r.px[((py0 + y) * rw + px0 + x) * 3 + c], c);
        } } }
        n += 1;
    } } } }
    Ok(VImage { patches, grid: (1, gh, gw), n_tokens: gh * gw / (ms * ms), hash })
}

/// Inkling 2 (transformers' Inkling2ImageProcessor): no resize; pad right / bottom to (patch * merge)-px blocks with -1
/// on the 0-255 scale, normalize ((v / 255 - mean) / std), one token per block in raster order. Patch vectors in the
/// tower's order: block, then its merge x merge sub-patches (row-major), each patch (y, x, channel).
pub fn preprocess_inkling(img: &Rgb, cfg: &VisionCfg, hash: u64) -> VImage {
    let (ps, ms) = (cfg.patch, cfg.merge);
    let bs = ps * ms;
    let (rows, cols) = (img.h.div_ceil(bs), img.w.div_ceil(bs));
    let pv = 3 * ps * ps;
    let mut patches = vec![0f32; rows * cols * ms * ms * pv];
    let pad: [f32; 3] = std::array::from_fn(|c| (-1.0f32 / 255.0 - cfg.mean[c]) / cfg.std[c]);
    let mut n = 0usize;
    for r in 0..rows { for cc in 0..cols { for m1 in 0..ms { for m2 in 0..ms {
        let dst = &mut patches[n * pv..(n + 1) * pv];
        for y in 0..ps { for x in 0..ps {
            let (yy, xx) = (r * bs + m1 * ps + y, cc * bs + m2 * ps + x);
            for c in 0..3 {
                dst[(y * ps + x) * 3 + c] = if yy < img.h && xx < img.w {
                    (img.px[(yy * img.w + xx) * 3 + c] as f32 / 255.0 - cfg.mean[c]) / cfg.std[c]
                } else { pad[c] };
            }
        } }
        n += 1;
    } } } }
    VImage { patches, grid: (1, rows, cols), n_tokens: rows * cols, hash }
}

pub fn hash_bytes(b: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &x in b { h ^= x as u64; h = h.wrapping_mul(0x100_0000_01b3); }
    h
}

// ------------------------------------------------------------------------------------------------------------- M-RoPE
/// Qwen3-VL `get_rope_index` for one sequence: 3D (t, h, w) positions of every token and the decode delta
/// (`position = cache_slot + delta` for tokens after the prompt). `images` are the grids of the image-pad runs in order.
pub fn rope_index(ids: &[u32], image_token: u32, images: &[(usize, usize, usize)], merge: usize) -> (Vec<[i32; 3]>, i32) {
    let mut pos = Vec::with_capacity(ids.len());
    let (mut next, mut i, mut img) = (0i32, 0usize, 0usize);
    while i < ids.len() {
        if ids[i] == image_token && img < images.len() {
            let (t, gh, gw) = images[img];
            let (lh, lw) = (gh / merge, gw / merge);
            let st = next;
            for tt in 0..t { for y in 0..lh { for x in 0..lw { pos.push([st + tt as i32, st + y as i32, st + x as i32]); } } }
            let n = t * lh * lw;
            i += n; img += 1;
            next = st + (t.max(lh).max(lw)) as i32;
        } else {
            pos.push([next; 3]); next += 1; i += 1;
        }
    }
    pos.truncate(ids.len());
    let delta = next - ids.len() as i32;
    (pos, delta)
}

/// Expand each single image-pad token of a rendered prompt into its image's token count (in order).
pub fn expand_pads(ids: &[u32], pad: u32, counts: &[usize]) -> Result<Vec<u32>, String> {
    let n = ids.iter().filter(|&&t| t == pad).count();
    if n != counts.len() { return Err(format!("prompt has {n} image placeholders for {} images", counts.len())); }
    let mut out = Vec::with_capacity(ids.len() + counts.iter().sum::<usize>());
    let mut i = 0;
    for &t in ids { if t == pad { out.extend(std::iter::repeat(pad).take(counts[i])); i += 1; } else { out.push(t); } }
    Ok(out)
}

/// Text that the chat template renders for one image (Qwen3-VL family).
pub const QWEN_IMAGE_TEXT: &str = "<|vision_start|><|image_pad|><|vision_end|>";
