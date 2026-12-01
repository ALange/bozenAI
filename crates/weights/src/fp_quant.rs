//! Decoders for the float-quantized expert formats of an oQ checkpoint (Inkling 2): `nvfp4` (4-bit E2M1 codes,
//! one E4M3 scale per 16 values, one FP32 scale per expert row-block) and `mxfp8` (8-bit E4M3 codes, one E8M0 scale
//! per 32 values). Same rule as MLX's `fp_dequantize` kernel (`fp_quantized.h`): the group scale is decoded from the
//! byte, multiplied by the tensor scale when there is one, then applied to every code in the group.

/// E2M1 with bias 1 (the NVFP4 value set): 0, .5, 1, 1.5, 2, 3, 4, 6, and their negatives.
const E2M1: [f32; 16] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0];

/// OCP E4M3 (bias 7, no infinity; E=15, M=7 is NaN).
pub fn e4m3(b: u8) -> f32 {
    let (sign, e, m) = ((b >> 7) as u32, (b >> 3) & 0xf, b & 7);
    let v = if e == 0 { (m as f32 / 8.0) * (-6.0f32).exp2() } else if e == 15 && m == 7 { f32::NAN } else { (1.0 + m as f32 / 8.0) * 2f32.powi(e as i32 - 7) };
    if sign == 0 { v } else { -v }
}

/// OCP E8M0: the byte is the exponent of an exact power of two (255 = NaN).
pub fn e8m0(b: u8) -> f32 {
    if b == 255 { f32::NAN } else { 2f32.powi(b as i32 - 127) }
}

/// `nvfp4`: `value = e2m1(code) * e4m3(scale) * global_scale / (448 * 6)`, scale per 16 values along `k`.
/// `codes` are little-endian nibbles (value i at bit 4*i), `scales` one byte per group.
pub fn dequantize_nvfp4(codes: &[u8], scales: &[u8], global_scale: f32, n: usize, k: usize, out: &mut [f32]) {
    let inv = global_scale / (448.0 * 6.0);
    for row in 0..n {
        for g in 0..k / 16 {
            let s = e4m3(scales[row * (k / 16) + g]) * inv;
            let base = row * k + g * 16;
            for i in 0..16 {
                let code = (codes[(base + i) / 2] >> ((i % 2) * 4)) & 0xf;
                out[base + i] = E2M1[code as usize] * s;
            }
        }
    }
}

/// `mxfp8`: `value = e4m3(code) * e8m0(scale)`, scale per 32 values along `k`, one code byte per value.
pub fn dequantize_mxfp8(codes: &[u8], scales: &[u8], n: usize, k: usize, out: &mut [f32]) {
    for row in 0..n {
        for g in 0..k / 32 {
            let s = e8m0(scales[row * (k / 32) + g]);
            let base = row * k + g * 32;
            for i in 0..32 {
                out[base + i] = e4m3(codes[base + i]) * s;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn float_tables() {
        assert_eq!(e4m3(0), 0.0);
        assert_eq!(e4m3(0x78), 256.0); // E=15, M=0
        assert_eq!(e4m3(0x7e), 448.0); // E=15, M=6, the largest finite value
        assert!(e4m3(0x7f).is_nan());
        assert_eq!(e4m3(0x38), 1.0);   // E=7, M=0
        assert_eq!(e4m3(0xb8), -1.0);
        assert_eq!(e8m0(127), 1.0);
        assert_eq!(e8m0(120), 1.0 / 128.0);
        assert_eq!(E2M1[7], 6.0);
        assert_eq!(E2M1[15], -6.0);
    }
}
