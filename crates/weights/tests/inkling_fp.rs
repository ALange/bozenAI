//! nvfp4 / mxfp8 expert decoders against MLX's `dequantize` on real Inkling-2-Mini expert tensors.
//! Golden data: tests/data/inkling_fp.bin, made by oracle/inkling_fp_ref.py.
use weights::fp_quant::{dequantize_mxfp8, dequantize_nvfp4};

#[test]
fn matches_mlx_reference() {
    let data = std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/inkling_fp.bin")).expect("golden data");
    assert_eq!(&data[..4], b"IFP1");
    let mut p = 4usize;
    let u32_at = |p: usize| u32::from_le_bytes(data[p..p + 4].try_into().unwrap());
    // (name, bits per value, group size, has a global scale)
    for (name, bits, group, global) in [("nvfp4", 4usize, 16usize, true), ("mxfp8", 8, 32, false)] {
        let (n, k) = (u32_at(p) as usize, u32_at(p + 4) as usize);
        p += 8;
        let gs = if global { let v = f32::from_le_bytes(data[p..p + 4].try_into().unwrap()); p += 4; v } else { 1.0 };
        let (code_bytes, scale_bytes, out_bytes) = (n * k * bits / 8, n * k / group, n * k * 4);
        let (codes, scales, want) = (&data[p..p + code_bytes], &data[p + code_bytes..p + code_bytes + scale_bytes], &data[p + code_bytes + scale_bytes..p + code_bytes + scale_bytes + out_bytes]);
        p += code_bytes + scale_bytes + out_bytes;
        let mut got = vec![0f32; n * k];
        match name {
            "nvfp4" => dequantize_nvfp4(codes, scales, gs, n, k, &mut got),
            _ => dequantize_mxfp8(codes, scales, n, k, &mut got),
        }
        let want: Vec<f32> = want.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        let exact = got.iter().zip(&want).filter(|(a, b)| a.to_bits() == b.to_bits()).count();
        let worst = got.iter().zip(&want).map(|(a, b)| (a - b).abs() / b.abs().max(1e-30)).fold(0f32, f32::max);
        eprintln!("{name}: {exact}/{} bit-exact, max rel diff {worst:e}", got.len());
        assert!(exact == got.len(), "{name} differs from MLX");
    }
    assert_eq!(p, data.len(), "golden file has trailing bytes");
}
