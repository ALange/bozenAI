//! Dequantizers for the GGML block formats found in GGUF files: one block-row of raw bytes -> f32 values.
//! Ported from `dequantize_row_*` in ggml/src/ggml-quants.c of llama.cpp (MIT License; see
//! licenses/ggml-LICENSE-MIT.txt). The float operations are kept in the reference order so results match it
//! bit for bit (checked against gguf-py's reference dequantizers by the unit tests).
use crate::gguf_grids::*;

/// GGML tensor element types BozenAI can decode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgmlType {
    F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2K, Q3K, Q4K, Q5K, Q6K,
    IQ2XXS, IQ2XS, IQ2S, IQ3XXS, IQ3S, IQ1S, IQ1M, IQ4NL, IQ4XS, TQ1_0, TQ2_0, MXFP4,
}

impl GgmlType {
    /// Map a GGUF type id. Fork-only or unsupported ids are an error with the id named.
    pub fn from_id(id: u32) -> Result<Self, String> {
        use GgmlType::*;
        Ok(match id {
            0 => F32, 1 => F16, 30 => BF16, 2 => Q4_0, 3 => Q4_1, 6 => Q5_0, 7 => Q5_1, 8 => Q8_0,
            10 => Q2K, 11 => Q3K, 12 => Q4K, 13 => Q5K, 14 => Q6K,
            16 => IQ2XXS, 17 => IQ2XS, 22 => IQ2S, 18 => IQ3XXS, 21 => IQ3S, 19 => IQ1S, 29 => IQ1M,
            20 => IQ4NL, 23 => IQ4XS, 34 => TQ1_0, 35 => TQ2_0, 39 => MXFP4,
            9 | 15 => return Err(format!("GGML type {id} (Q8_1/Q8_K) is an intermediate type, not a storage type")),
            24..=28 => return Err(format!("GGML integer/f64 type {id} is not a weight type")),
            40..=43 | 63..=66 => return Err(format!("GGML type {id} is a fork-specific format that BozenAI does not support")),
            _ => return Err(format!("unknown GGML type {id}")),
        })
    }

    /// (values per block, bytes per block)
    pub fn block(self) -> (usize, usize) {
        use GgmlType::*;
        match self {
            F32 => (1, 4), F16 | BF16 => (1, 2),
            Q4_0 => (32, 18), Q4_1 => (32, 20), Q5_0 => (32, 22), Q5_1 => (32, 24), Q8_0 => (32, 34),
            Q2K => (256, 84), Q3K => (256, 110), Q4K => (256, 144), Q5K => (256, 176), Q6K => (256, 210),
            IQ2XXS => (256, 66), IQ2XS => (256, 74), IQ2S => (256, 82), IQ3XXS => (256, 98), IQ3S => (256, 110),
            IQ1S => (256, 50), IQ1M => (256, 56), IQ4NL => (32, 18), IQ4XS => (256, 136),
            TQ1_0 => (256, 54), TQ2_0 => (256, 66), MXFP4 => (32, 17),
        }
    }

    pub fn name(self) -> &'static str {
        use GgmlType::*;
        match self {
            F32 => "F32", F16 => "F16", BF16 => "BF16", Q4_0 => "Q4_0", Q4_1 => "Q4_1", Q5_0 => "Q5_0", Q5_1 => "Q5_1",
            Q8_0 => "Q8_0", Q2K => "Q2_K", Q3K => "Q3_K", Q4K => "Q4_K", Q5K => "Q5_K", Q6K => "Q6_K",
            IQ2XXS => "IQ2_XXS", IQ2XS => "IQ2_XS", IQ2S => "IQ2_S", IQ3XXS => "IQ3_XXS", IQ3S => "IQ3_S",
            IQ1S => "IQ1_S", IQ1M => "IQ1_M", IQ4NL => "IQ4_NL", IQ4XS => "IQ4_XS", TQ1_0 => "TQ1_0",
            TQ2_0 => "TQ2_0", MXFP4 => "MXFP4",
        }
    }

    /// Bytes of a row of `n` values (`n` must be a multiple of the block size).
    pub fn row_bytes(self, n: usize) -> usize { let (b, s) = self.block(); n / b * s }
}

/// IEEE half -> f32 (exact, including subnormals, inf and NaN).
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if man == 0 { sign } else {
            // subnormal: normalize
            let mut e: i32 = -14;
            let mut m = man;
            while m & 0x400 == 0 { m <<= 1; e -= 1; }
            sign | (((e + 127) as u32) << 23) | ((m & 0x3ff) << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (man << 13)
    } else {
        sign | ((exp + 112) << 23) | (man << 13)
    };
    f32::from_bits(bits)
}

#[inline] fn h(b: &[u8], o: usize) -> f32 { f16_to_f32(u16::from_le_bytes([b[o], b[o + 1]])) }
#[inline] fn u16le(b: &[u8], o: usize) -> u16 { u16::from_le_bytes([b[o], b[o + 1]]) }
#[inline] fn u32le(b: &[u8], o: usize) -> u32 { u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]) }
#[inline] fn grid8(g: u64, j: usize) -> u8 { (g >> (8 * j)) as u8 }
#[inline] fn sgn(signs: u8, j: usize) -> f32 { if signs & KMASK_IQ2XS[j] != 0 { -1.0 } else { 1.0 } }

fn e8m0_to_fp32_half(x: u8) -> f32 {
    let bits = if x < 2 { 0x0020_0000u32 << x } else { ((x as u32) - 1) << 23 };
    f32::from_bits(bits)
}

fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 { (q[j] & 63, q[j + 4] & 63) } else {
        ((q[j + 4] & 0xf) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4))
    }
}

/// Dequantize `src` (whole blocks) of type `t` into `y` (`y.len()` values).
pub fn dequantize(t: GgmlType, src: &[u8], y: &mut [f32]) {
    let (bs, bb) = t.block();
    assert!(y.len() % bs == 0 && src.len() >= y.len() / bs * bb, "dequantize {}: {} values from {} bytes", t.name(), y.len(), src.len());
    for (x, out) in src.chunks_exact(bb).zip(y.chunks_exact_mut(bs)) {
        block(t, x, out);
    }
}

fn block(t: GgmlType, x: &[u8], y: &mut [f32]) {
    use GgmlType::*;
    match t {
        F32 => y[0] = f32::from_le_bytes([x[0], x[1], x[2], x[3]]),
        F16 => y[0] = h(x, 0),
        BF16 => y[0] = f32::from_bits((u16le(x, 0) as u32) << 16),
        Q4_0 => { let d = h(x, 0); let qs = &x[2..18];
            for j in 0..16 { y[j] = ((qs[j] & 0xf) as i32 - 8) as f32 * d; y[j + 16] = ((qs[j] >> 4) as i32 - 8) as f32 * d; } }
        Q4_1 => { let (d, m) = (h(x, 0), h(x, 2)); let qs = &x[4..20];
            for j in 0..16 { y[j] = (qs[j] & 0xf) as f32 * d + m; y[j + 16] = (qs[j] >> 4) as f32 * d + m; } }
        Q5_0 => { let d = h(x, 0); let qh = u32le(x, 2); let qs = &x[6..22];
            for j in 0..16 {
                let xh0 = (((qh >> j) << 4) & 0x10) as u8; let xh1 = ((qh >> (j + 12)) & 0x10) as u8;
                y[j] = (((qs[j] & 0xf) | xh0) as i32 - 16) as f32 * d;
                y[j + 16] = (((qs[j] >> 4) | xh1) as i32 - 16) as f32 * d;
            } }
        Q5_1 => { let (d, m) = (h(x, 0), h(x, 2)); let qh = u32le(x, 4); let qs = &x[8..24];
            for j in 0..16 {
                let xh0 = (((qh >> j) << 4) & 0x10) as u8; let xh1 = ((qh >> (j + 12)) & 0x10) as u8;
                y[j] = ((qs[j] & 0xf) | xh0) as f32 * d + m;
                y[j + 16] = ((qs[j] >> 4) | xh1) as f32 * d + m;
            } }
        Q8_0 => { let d = h(x, 0); for j in 0..32 { y[j] = (x[2 + j] as i8) as f32 * d; } }
        MXFP4 => { let d = e8m0_to_fp32_half(x[0]); let qs = &x[1..17];
            for j in 0..16 { y[j] = KVALUES_FP4[(qs[j] & 0xf) as usize] as f32 * d; y[j + 16] = KVALUES_FP4[(qs[j] >> 4) as usize] as f32 * d; } }
        Q2K => { // scales[16], qs[64], d, dmin
            let (sc, qs) = (&x[0..16], &x[16..80]); let (d, min) = (h(x, 80), h(x, 82));
            let (mut is, mut o) = (0usize, 0usize);
            for n in 0..2 { let q = &qs[n * 32..]; let mut shift = 0;
                for _ in 0..4 {
                    for half in 0..2 { let s = sc[is]; is += 1;
                        let (dl, ml) = (d * (s & 0xf) as f32, min * (s >> 4) as f32);
                        for l in 0..16 { y[o] = dl * ((q[l + 16 * half] >> shift) & 3) as i8 as f32 - ml; o += 1; } }
                    shift += 2;
                } } }
        Q3K => { // hmask[32], qs[64], scales[12], d
            let (hm, qs, s12) = (&x[0..32], &x[32..96], &x[96..108]); let d_all = h(x, 108);
            let (k1, k2) = (0x0303_0303u32, 0x0f0f_0f0fu32);
            let mut a = [u32le(s12, 0), u32le(s12, 4), u32le(s12, 8), 0u32];
            let tmp = a[2];
            a[2] = ((a[0] >> 4) & k2) | (((tmp >> 4) & k1) << 4);
            a[3] = ((a[1] >> 4) & k2) | (((tmp >> 6) & k1) << 4);
            a[0] = (a[0] & k2) | ((tmp & k1) << 4);
            a[1] = (a[1] & k2) | (((tmp >> 2) & k1) << 4);
            let scales: Vec<i8> = a.iter().flat_map(|w| w.to_le_bytes()).map(|b| b as i8).collect();
            let (mut is, mut o, mut m) = (0usize, 0usize, 1u8);
            for n in 0..2 { let q = &qs[n * 32..]; let mut shift = 0;
                for _ in 0..4 {
                    for half in 0..2 {
                        let dl = d_all * (scales[is] as i32 - 32) as f32; is += 1;
                        for l in 0..16 { let li = l + 16 * half;
                            let v = ((q[li] >> shift) & 3) as i8 as i32 - if hm[li] & m != 0 { 0 } else { 4 };
                            y[o] = dl * v as f32; o += 1; } }
                    shift += 2; m <<= 1;
                } } }
        Q4K => { let (d, min) = (h(x, 0), h(x, 2)); let s12 = &x[4..16]; let qs = &x[16..144];
            let mut o = 0;
            for jj in 0..4 { let q = &qs[jj * 32..];
                let (sc1, m1) = scale_min_k4(2 * jj, s12); let (sc2, m2) = scale_min_k4(2 * jj + 1, s12);
                let (d1, mm1, d2, mm2) = (d * sc1 as f32, min * m1 as f32, d * sc2 as f32, min * m2 as f32);
                for l in 0..32 { y[o] = d1 * (q[l] & 0xf) as f32 - mm1; o += 1; }
                for l in 0..32 { y[o] = d2 * (q[l] >> 4) as f32 - mm2; o += 1; } } }
        Q5K => { let (d, min) = (h(x, 0), h(x, 2)); let s12 = &x[4..16]; let qh = &x[16..48]; let ql = &x[48..176];
            let (mut o, mut u1, mut u2) = (0, 1u8, 2u8);
            for jj in 0..4 { let q = &ql[jj * 32..];
                let (sc1, m1) = scale_min_k4(2 * jj, s12); let (sc2, m2) = scale_min_k4(2 * jj + 1, s12);
                let (d1, mm1, d2, mm2) = (d * sc1 as f32, min * m1 as f32, d * sc2 as f32, min * m2 as f32);
                for l in 0..32 { y[o] = d1 * ((q[l] & 0xf) as i32 + if qh[l] & u1 != 0 { 16 } else { 0 }) as f32 - mm1; o += 1; }
                for l in 0..32 { y[o] = d2 * ((q[l] >> 4) as i32 + if qh[l] & u2 != 0 { 16 } else { 0 }) as f32 - mm2; o += 1; }
                u1 <<= 2; u2 <<= 2; } }
        Q6K => { // ql[128], qh[64], scales[16] (i8), d
            let d = h(x, 208);
            for n in 0..2 {
                let (ql, qh, sc) = (&x[n * 64..], &x[128 + n * 32..], &x[192 + n * 8..]);
                let yo = &mut y[n * 128..];
                for l in 0..32 { let is = l / 16;
                    let q1 = ((ql[l] & 0xf) | ((qh[l] & 3) << 4)) as i8 as i32 - 32;
                    let q2 = ((ql[l + 32] & 0xf) | (((qh[l] >> 2) & 3) << 4)) as i8 as i32 - 32;
                    let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i8 as i32 - 32;
                    let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i8 as i32 - 32;
                    yo[l] = d * (sc[is] as i8) as f32 * q1 as f32;
                    yo[l + 32] = d * (sc[is + 2] as i8) as f32 * q2 as f32;
                    yo[l + 64] = d * (sc[is + 4] as i8) as f32 * q3 as f32;
                    yo[l + 96] = d * (sc[is + 6] as i8) as f32 * q4 as f32;
                } } }
        TQ1_0 => { // qs[48], qh[4], d
            let (qs, qh) = (&x[0..48], &x[48..52]); let d = h(x, 52);
            let pow3 = [1u8, 3, 9, 27, 81, 243];
            let tern = |b: u8, n: usize| -> f32 { let q = b.wrapping_mul(pow3[n]); let xi = ((q as u16 * 3) >> 8) as i16; (xi - 1) as f32 };
            let mut o = 0;
            for n in 0..5 { for m in 0..32 { y[o] = tern(qs[m], n) * d; o += 1; } }
            for n in 0..5 { for m in 0..16 { y[o] = tern(qs[32 + m], n) * d; o += 1; } }
            for n in 0..4 { for j in 0..4 { y[o] = tern(qh[j], n) * d; o += 1; } } }
        TQ2_0 => { let qs = &x[0..64]; let d = h(x, 64); let mut o = 0;
            for j in (0..64).step_by(32) { for l in 0..4 { for m in 0..32 {
                let q = ((qs[j + m] >> (l * 2)) & 3) as i8; y[o] = (q - 1) as f32 * d; o += 1; } } } }
        IQ2XXS => { let d = h(x, 0); let qs = &x[2..66]; let mut o = 0;
            for ib in 0..8 {
                let a0 = u32le(qs, 8 * ib); let a1 = u32le(qs, 8 * ib + 4);
                let db = d * (0.5f32 + (a1 >> 28) as f32) * 0.25f32;
                for l in 0..4 {
                    let g = IQ2XXS_GRID[((a0 >> (8 * l)) & 0xff) as usize];
                    let signs = KSIGNS_IQ2XS[((a1 >> (7 * l)) & 127) as usize];
                    for j in 0..8 { y[o + j] = db * grid8(g, j) as f32 * sgn(signs, j); }
                    o += 8;
                } } }
        IQ2XS => { let d = h(x, 0); let qs = &x[2..66]; let scales = &x[66..74]; let mut o = 0;
            for ib in 0..8 {
                let db = [d * (0.5f32 + (scales[ib] & 0xf) as f32) * 0.25f32, d * (0.5f32 + (scales[ib] >> 4) as f32) * 0.25f32];
                for l in 0..4 { let q = u16le(qs, 2 * (4 * ib + l));
                    let g = IQ2XS_GRID[(q & 511) as usize]; let signs = KSIGNS_IQ2XS[(q >> 9) as usize];
                    for j in 0..8 { y[o + j] = db[l / 2] * grid8(g, j) as f32 * sgn(signs, j); }
                    o += 8; } } }
        IQ2S => { let d = h(x, 0); let qs_all = &x[2..66]; let qh = &x[66..74]; let scales = &x[74..82]; let mut o = 0;
            for ib in 0..8 {
                let db = [d * (0.5f32 + (scales[ib] & 0xf) as f32) * 0.25f32, d * (0.5f32 + (scales[ib] >> 4) as f32) * 0.25f32];
                let qs = &qs_all[4 * ib..]; let signs = &qs_all[32 + 4 * ib..];
                for l in 0..4 { let dl = db[l / 2];
                    let idx = qs[l] as usize | ((((qh[ib] as u32) << (8 - 2 * l)) & 0x300) as usize);
                    let g = IQ2S_GRID[idx];
                    for j in 0..8 { y[o + j] = dl * grid8(g, j) as f32 * sgn(signs[l], j); }
                    o += 8; } } }
        IQ3XXS => { let d = h(x, 0); let qs_all = &x[2..66]; let ss = &x[66..98]; let mut o = 0;
            for ib in 0..8 { let a = u32le(ss, 4 * ib); let qs = &qs_all[8 * ib..];
                let db = d * (0.5f32 + (a >> 28) as f32) * 0.5f32;
                for l in 0..4 { let signs = KSIGNS_IQ2XS[((a >> (7 * l)) & 127) as usize];
                    let g1 = IQ3XXS_GRID[qs[2 * l] as usize]; let g2 = IQ3XXS_GRID[qs[2 * l + 1] as usize];
                    for j in 0..4 {
                        y[o + j] = db * ((g1 >> (8 * j)) as u8) as f32 * sgn(signs, j);
                        y[o + j + 4] = db * ((g2 >> (8 * j)) as u8) as f32 * sgn(signs, j + 4);
                    }
                    o += 8; } } }
        IQ3S => { // d, qs[64], qh[8], signs[32], scales[4]
            let d = h(x, 0); let qs_all = &x[2..66]; let qh_all = &x[66..74]; let sg_all = &x[74..106]; let sc = &x[106..110];
            let mut o = 0;
            for ib2 in 0..4 {
                let db = [d * (1 + 2 * (sc[ib2] & 0xf) as i32) as f32, d * (1 + 2 * (sc[ib2] >> 4) as i32) as f32];
                for half in 0..2 {
                    let qs = &qs_all[16 * ib2 + 8 * half..]; let signs = &sg_all[8 * ib2 + 4 * half..];
                    let qh = qh_all[2 * ib2 + half] as u32;
                    for l in 0..4 {
                        let i1 = qs[2 * l] as u32 | ((qh << (8 - 2 * l)) & 256);
                        let i2 = qs[2 * l + 1] as u32 | ((qh << (7 - 2 * l)) & 256);
                        let (g1, g2) = (IQ3S_GRID[i1 as usize], IQ3S_GRID[i2 as usize]);
                        for j in 0..4 {
                            y[o + j] = db[half] * ((g1 >> (8 * j)) as u8) as f32 * sgn(signs[l], j);
                            y[o + j + 4] = db[half] * ((g2 >> (8 * j)) as u8) as f32 * sgn(signs[l], j + 4);
                        }
                        o += 8;
                    } } } }
        IQ1S => { let d = h(x, 0); let qs_all = &x[2..34]; let mut o = 0;
            for ib in 0..8 { let qh = u16le(x, 34 + 2 * ib) as u32; let qs = &qs_all[4 * ib..];
                let dl = d * (2 * ((qh >> 12) & 7) + 1) as f32;
                let delta = if qh & 0x8000 != 0 { -0.125f32 } else { 0.125f32 };
                for l in 0..4 {
                    let g = IQ1S_GRID[(qs[l] as u32 | (((qh >> (3 * l)) & 7) << 8)) as usize];
                    for j in 0..8 { y[o + j] = dl * ((grid8(g, j) as i8) as f32 + delta); }
                    o += 8;
                } } }
        IQ1M => { // qs[32], qh[16], scales[8]
            let qs_all = &x[0..32]; let qh_all = &x[32..48];
            let sc = [u16le(x, 48), u16le(x, 50), u16le(x, 52), u16le(x, 54)];
            let su = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
            let d = f16_to_f32(su);
            let mut o = 0;
            for ib in 0..8 {
                let s = sc[ib / 2] as u32;
                let dl1 = d * (2 * ((s >> (6 * (ib % 2))) & 7) + 1) as f32;
                let dl2 = d * (2 * ((s >> (6 * (ib % 2) + 3)) & 7) + 1) as f32;
                let (qs, qh) = (&qs_all[4 * ib..], &qh_all[2 * ib..]);
                let idx = [qs[0] as u32 | ((qh[0] as u32) << 8 & 0x700), qs[1] as u32 | ((qh[0] as u32) << 4 & 0x700),
                           qs[2] as u32 | ((qh[1] as u32) << 8 & 0x700), qs[3] as u32 | ((qh[1] as u32) << 4 & 0x700)];
                let dlt = |b: u8| if b != 0 { -0.125f32 } else { 0.125f32 };
                let delta = [dlt(qh[0] & 0x08), dlt(qh[0] & 0x80), dlt(qh[1] & 0x08), dlt(qh[1] & 0x80)];
                for l in 0..4 { let g = IQ1S_GRID[idx[l] as usize]; let dl = if l < 2 { dl1 } else { dl2 };
                    for j in 0..8 { y[o + j] = dl * ((grid8(g, j) as i8) as f32 + delta[l]); }
                    o += 8; } } }
        IQ4NL => { let d = h(x, 0); let qs = &x[2..18];
            for j in 0..16 { y[j] = d * KVALUES_IQ4NL[(qs[j] & 0xf) as usize] as f32; y[j + 16] = d * KVALUES_IQ4NL[(qs[j] >> 4) as usize] as f32; } }
        IQ4XS => { // d, scales_h(u16), scales_l[4], qs[128]
            let d = h(x, 0); let sh = u16le(x, 2) as u32; let sl = &x[4..8]; let qs_all = &x[8..136];
            for ib in 0..8 {
                let ls = (((sl[ib / 2] >> (4 * (ib % 2))) & 0xf) as u32) | (((sh >> (2 * ib)) & 3) << 4);
                let dl = d * (ls as i32 - 32) as f32;
                let qs = &qs_all[16 * ib..]; let yo = &mut y[32 * ib..];
                for j in 0..16 { yo[j] = dl * KVALUES_IQ4NL[(qs[j] & 0xf) as usize] as f32; yo[j + 16] = dl * KVALUES_IQ4NL[(qs[j] >> 4) as usize] as f32; }
            } }
    }
}
