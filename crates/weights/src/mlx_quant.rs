//! CPU encoder for MLX's affine quantization, the layout every BozenAI kernel reads: per row, a little-endian
//! bitstream of `bits`-bit codes (value i at bit i*bits), plus one bf16 scale and bias per `group_size` values;
//! dequant = scale * q + bias. Same rule as MLX's `affine_quantize` kernel: the larger-magnitude group edge is
//! represented exactly (the scale takes its sign), so re-quantizing an MLX-dequantized tensor gives back its codes.

/// f32 -> bf16 bits, round to nearest even (NaN stays NaN).
pub fn bf16(x: f32) -> u16 {
    let u = x.to_bits();
    if x.is_nan() { return ((u >> 16) | 0x40) as u16; }
    ((u + 0x7fff + ((u >> 16) & 1)) >> 16) as u16
}

pub struct Quantized {
    /// packed codes, rows * k * bits / 8 bytes (k * bits must be a multiple of 32)
    pub w: Vec<u8>,
    /// bf16 bits, rows * k / group_size each
    pub scales: Vec<u16>,
    pub biases: Vec<u16>,
}

/// Quantize one group. Three affine candidates are scored by squared error with the scale and bias rounded to bf16
/// (what the kernels read), and the best is kept:
/// - MLX's rule (the larger-magnitude edge is exact and zero lands on a code),
/// - plain min/max (bias = min, positive scale),
/// - min/max from the top (bias = max, negative scale).
/// This is never worse than MLX's rule alone and reproduces values that already sit on an affine grid, so converting
/// an already-quantized tensor (a dequantized GGUF / MLX checkpoint) is near-lossless. Returns (scale, bias) bf16 bits.
fn group(x: &[f32], bits: u32, codes: &mut [u8], tmp: &mut [u8]) -> (u16, u16) {
    let n_bins = ((1u32 << bits) - 1) as f32;
    let eps = 1e-7f32;
    let (mut lo, mut hi) = (f32::MAX, -f32::MAX);
    for &v in x { lo = lo.min(v); hi = hi.max(v); }
    let range = ((hi - lo) / n_bins).max(eps);
    // MLX rule
    let side = lo.abs() > hi.abs();
    let mut s_mlx = if side { range } else { -range };
    let edge = if side { lo } else { hi };
    let q0 = (edge / s_mlx).round();
    let b_mlx = if q0 == 0.0 { 0.0 } else { s_mlx = edge / q0; edge };
    // grid candidate: values that already sit on an affine grid (a dequantized quantized tensor) have the grid step as
    // their smallest non-zero gap; when that step spans the group in <= n_bins codes it reproduces them exactly
    let mut sorted: [f32; 256] = [0.0; 256];
    let n = x.len().min(256);
    sorted[..n].copy_from_slice(&x[..n]);
    sorted[..n].sort_unstable_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mut gap = f32::INFINITY;
    // a real grid step is at least range / n_bins; gaps well below that are noise between values of the same code
    // (e.g. two Q8_0 blocks with different scales inside one group), not steps
    let min_step = (hi - lo) / n_bins * 0.5;
    for w in sorted[..n].windows(2) { let d = w[1] - w[0]; if d > min_step && d < gap { gap = d; } }
    // the smallest gap can be a multiple of the step (wide codes, few values): take the largest gap/m that puts every
    // value on a whole code
    // Noise-tolerant: values that were rounded once more (e.g. stored in bf16/f16 after dequantization) sit within a
    // small fraction of a step of the grid; the grid is then refitted by least squares over the detected codes.
    let mut grid: Option<(f32, f32)> = None;
    let mut raw_grid: Option<f32> = None;
    let mut n_det = n_bins as i64;   // steps spanned by the detected grid (hi = lo + n_det * step)
    if gap.is_finite() {
        // the step from the whole span (span / whole number of steps) is far less noisy than the smallest gap itself
        let span = hi - lo;
        'find: for m in 1..=8 {
            let base = gap / m as f32;
            let n0 = (span / base).round() as i64;
            if n0 > n_bins as i64 + 1 { break; }
            for n in [n0, n0 - 1, n0 + 1] {
              if n < 1 || n > n_bins as i64 { continue; }
              let st = span / n as f32;
              if x.iter().all(|&v| { let t = (v - lo) / st; (t - t.round()).abs() < 0.3 }) {
                raw_grid = Some(st); n_det = n;
                let (mut sc, mut sv, mut scc, mut scv) = (0f64, 0f64, 0f64, 0f64);
                for &v in x { let c = ((v - lo) / st).round() as f64; sc += c; sv += v as f64; scc += c * c; scv += c * v as f64; }
                let n = x.len() as f64;
                let var = scc - sc * sc / n;
                if var > 0.0 {
                    let s_ = (scv - sc * sv / n) / var;
                    let b_ = (sv - s_ * sc) / n;
                    grid = Some((s_ as f32, b_ as f32));
                }
                break 'find;
              }
            }
        }
    }
    let (g, glo) = grid.unwrap_or((range, lo));
    // the top edge of the detected grid (when the original stored its bias at the top, it is the bf16-exact edge)
    let ghi = glo + g * n_det as f32;
    let f = |h: u16| f32::from_bits((h as u32) << 16);
    let mut best = (f32::INFINITY, 0u16, 0u16);
    let rg = raw_grid.unwrap_or(range);
    for (s, b) in [(s_mlx, b_mlx), (range, lo), (-range, hi), (g, glo), (-g, ghi), (rg, lo), (-rg, hi), (-g, hi)] {
        let (sh, bh) = (bf16(s), bf16(b));
        let (sv, bv) = (f(sh), f(bh));
        if sv == 0.0 || !sv.is_finite() { continue; }
        let mut err = 0f32;
        for (c, &v) in tmp.iter_mut().zip(x) {
            let q = ((v - bv) / sv).round().clamp(0.0, n_bins);
            *c = q as u8;
            let d = sv * q + bv - v; err += d * d;
        }
        if err < best.0 { best = (err, sh, bh); codes.copy_from_slice(tmp); }
    }
    if best.0.is_infinite() { codes.fill(0); return (bf16(eps), bf16(lo)); }   // degenerate (non-finite) group
    (best.1, best.2)
}

/// Quantize a row-major [rows][k] f32 matrix. `k` must be a multiple of `group_size`, and `k * bits` of 32.
pub fn quantize(x: &[f32], rows: usize, k: usize, bits: u32, group_size: usize) -> Quantized {
    assert!(matches!(bits, 2 | 3 | 4 | 5 | 6 | 8), "bits {bits}");
    assert!(k % group_size == 0 && (k * bits as usize) % 32 == 0 && x.len() == rows * k, "quantize {rows}x{k} b{bits} g{group_size}");
    let row_bytes = k * bits as usize / 8;
    let gpr = k / group_size;
    let mut q = Quantized { w: vec![0u8; rows * row_bytes], scales: vec![0u16; rows * gpr], biases: vec![0u16; rows * gpr] };
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8).min(rows.max(1));
    let per = rows.div_ceil(threads);
    std::thread::scope(|s| {
        let mut w = q.w.as_mut_slice(); let mut sc = q.scales.as_mut_slice(); let mut bi = q.biases.as_mut_slice();
        let mut r0 = 0;
        while r0 < rows {
            let r1 = (r0 + per).min(rows);
            let (wh, wt) = w.split_at_mut((r1 - r0) * row_bytes); w = wt;
            let (sh, st) = sc.split_at_mut((r1 - r0) * gpr); sc = st;
            let (bh, bt) = bi.split_at_mut((r1 - r0) * gpr); bi = bt;
            let xs = &x[r0 * k..r1 * k];
            s.spawn(move || {
                let mut codes = vec![0u8; group_size]; let mut tmp = vec![0u8; group_size];
                for r in 0..r1 - r0 {
                    let row = &xs[r * k..(r + 1) * k];
                    let out = &mut wh[r * row_bytes..(r + 1) * row_bytes];
                    let mut acc: u64 = 0; let mut nacc = 0u32; let mut ob = 0usize;
                    for g in 0..gpr {
                        let (s_, b_) = group(&row[g * group_size..(g + 1) * group_size], bits, &mut codes, &mut tmp);
                        sh[r * gpr + g] = s_; bh[r * gpr + g] = b_;
                        for &c in &codes {
                            acc |= (c as u64) << nacc; nacc += bits;
                            while nacc >= 8 { out[ob] = acc as u8; ob += 1; acc >>= 8; nacc -= 8; }
                        }
                    }
                    debug_assert!(nacc == 0 && ob == row_bytes);
                }
            });
            r0 = r1;
        }
    });
    q
}

/// Dequantize (for tests and diagnostics): the kernels' formula with bf16 scale/bias.
pub fn dequantize(q: &Quantized, rows: usize, k: usize, bits: u32, group_size: usize) -> Vec<f32> {
    let row_bytes = k * bits as usize / 8;
    let gpr = k / group_size;
    let f = |h: u16| f32::from_bits((h as u32) << 16);
    let mut y = vec![0f32; rows * k];
    for r in 0..rows {
        let row = &q.w[r * row_bytes..(r + 1) * row_bytes];
        for i in 0..k {
            let bit = i * bits as usize;
            let mut v: u32 = 0;
            for b in 0..bits as usize { let p = bit + b; v |= (((row[p / 8] >> (p % 8)) & 1) as u32) << b; }
            let g = r * gpr + i / group_size;
            y[r * k + i] = f(q.scales[g]) * v as f32 + f(q.biases[g]);
        }
    }
    y
}

#[cfg(test)]
mod tests {
    use super::*;
    /// The property GGUF round trips rely on: re-quantizing dequantized MLX values gives back the same codes and
    /// (to bf16) the same scales and biases, for every supported width.
    #[test]
    fn requantize_is_idempotent() {
        for bits in [4u32, 6, 8] {
            let (rows, k) = (5, 256);
            let x: Vec<f32> = (0..rows * k).map(|i| (((i * 2654435761usize) >> 7) % 1000) as f32 / 400.0 - 1.1 + (i / k) as f32 * 0.3).collect();
            let q1 = quantize(&x, rows, k, bits, 64);
            let y1 = dequantize(&q1, rows, k, bits, 64);
            let q2 = quantize(&y1, rows, k, bits, 64);
            let y2 = dequantize(&q2, rows, k, bits, 64);
            let step = 3.3 / ((1u32 << bits) - 1) as f32;
            let err = y1.iter().zip(&y2).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            // (8-bit: the bf16 scale's own rounding is a sizeable fraction of a step)
            let tol = if bits == 8 { step * 0.2 } else { step * 0.02 };
            assert!(err <= tol, "bits {bits}: re-quantized values moved by {err} (step {step})");
            // and the first pass is a good fit
            let e1 = x.iter().zip(&y1).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            // 8-bit: the bf16 scale (8-bit mantissa) alone moves the top codes by up to ~half a step
            let tol = if bits == 8 { step * 1.1 } else { step * 0.6 };
            assert!(e1 <= tol, "bits {bits}: first-pass max err {e1} (step {step})");
        }
    }
    /// Dequantized values that went through bf16 storage once more still map back to the same grid.
    #[test]
    fn grid_survives_bf16_noise() {
        let (rows, k) = (8, 256);
        let x: Vec<f32> = (0..rows * k).map(|i| (((i * 2654435761usize) >> 9) % 997) as f32 / 300.0 - 1.6).collect();
        let q1 = quantize(&x, rows, k, 4, 64);
        let y1: Vec<f32> = dequantize(&q1, rows, k, 4, 64).iter().map(|&v| f32::from_bits((bf16(v) as u32) << 16)).collect();
        let q2 = quantize(&y1, rows, k, 4, 64);
        let diff = q1.w.iter().zip(&q2.w).filter(|(a, b)| a != b).count();
        assert!(diff * 200 <= q1.w.len(), "{diff} of {} code bytes changed", q1.w.len());
    }
    /// Grid values perturbed by a second, independent 8-bit quantization per 32 values (a Q8_0 GGUF of a 4-bit model).
    #[test]
    fn grid_survives_q8_blocks() {
        let (rows, k) = (8, 256);
        let x: Vec<f32> = (0..rows * k).map(|i| (((i * 2654435761usize) >> 9) % 997) as f32 / 300.0 - 1.6).collect();
        let q1 = quantize(&x, rows, k, 4, 64);
        let mut y = dequantize(&q1, rows, k, 4, 64);
        for blk in y.chunks_mut(32) {
            let d = blk.iter().fold(0f32, |m, v| m.max(v.abs())) / 127.0;
            for v in blk.iter_mut() { *v = (*v / d).round() * d; }
        }
        let q2 = quantize(&y, rows, k, 4, 64);
        let y1 = dequantize(&q1, rows, k, 4, 64);
        let y2 = dequantize(&q2, rows, k, 4, 64);
        let (num, den) = y1.iter().zip(&y2).fold((0f64, 0f64), |(n, d), (a, b)| (n + ((a - b) as f64).powi(2), d + (*a as f64).powi(2)));
        assert!((num / den).sqrt() < 2e-3, "rel_rms {:e}", (num / den).sqrt());
    }
    fn f16_round(v: f32) -> f32 {
        // round to the nearest IEEE half (normal range), as a GGUF F16 export does
        if v == 0.0 { return 0.0; }
        let e = v.abs().log2().floor().max(-14.0);
        let ulp = 2f32.powf(e - 10.0);
        (v / ulp).round() * ulp
    }
    /// Every width survives the f16 storage of an F16 GGUF export (values ~0.05, as in real projections).
    #[test]
    fn grid_survives_f16_export() {
        for bits in [4u32, 6, 8] {
            let (rows, k) = (16, 256);
            let x: Vec<f32> = (0..rows * k).map(|i| ((((i * 2654435761usize) >> 9) % 997) as f32 / 997.0 - 0.55) * 0.11).collect();
            let q1 = quantize(&x, rows, k, bits, 64);
            let y: Vec<f32> = dequantize(&q1, rows, k, bits, 64).iter().map(|&v| f16_round(v)).collect();
            let q2 = quantize(&y, rows, k, bits, 64);
            let diff = q1.w.iter().zip(&q2.w).filter(|(a, b)| a != b).count();
            assert!(diff * 100 <= q1.w.len(), "bits {bits}: {diff} of {} code bytes changed", q1.w.len());
        }
    }
    #[test]
    fn bf16_rounding() {
        assert_eq!(bf16(1.0), 0x3f80);
        assert_eq!(f32::from_bits((bf16(1.00390625) as u32) << 16), 1.0);      // tie -> even
        assert_eq!(f32::from_bits((bf16(1.01171875) as u32) << 16), 1.015625); // tie -> even (up)
    }
}
