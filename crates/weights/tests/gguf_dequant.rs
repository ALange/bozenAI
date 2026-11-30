//! Every GGML dequantizer against llama.cpp's reference (gguf-py quants.py), on random valid blocks.
//! Golden data: tests/data/gguf_dequant_ref.bin, made by oracle/gguf_dequant_ref.py.
use weights::gguf_dequant::{dequantize, GgmlType};

#[test]
fn matches_llama_cpp_reference() {
    let data = std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/gguf_dequant_ref.bin")).expect("golden data");
    let (mut p, mut types, mut bad) = (0usize, 0usize, Vec::new());
    let u32_at = |p: usize| u32::from_le_bytes(data[p..p + 4].try_into().unwrap());
    while p < data.len() {
        let (id, nv, nb) = (u32_at(p), u32_at(p + 4) as usize, u32_at(p + 8) as usize);
        p += 12;
        let raw = &data[p..p + nb]; p += nb;
        let want: Vec<f32> = data[p..p + 4 * nv].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        p += 4 * nv;
        let t = GgmlType::from_id(id).unwrap();
        let mut got = vec![0f32; nv];
        dequantize(t, raw, &mut got);
        let exact = got.iter().zip(&want).filter(|(a, b)| a.to_bits() == b.to_bits()).count();
        let maxrel = got.iter().zip(&want).map(|(a, b)| (a - b).abs() / b.abs().max(1e-30)).fold(0f32, f32::max);
        if maxrel > 1e-6 { bad.push(format!("{}: {exact}/{nv} bit-exact, max rel diff {maxrel:e}", t.name())); }
        else if exact != nv { eprintln!("{}: {exact}/{nv} bit-exact (max rel diff {maxrel:e}, rounding order)", t.name()); }
        types += 1;
    }
    assert_eq!(types, 24, "golden file covers 24 types");
    assert!(bad.is_empty(), "dequantizer mismatches:\n{}", bad.join("\n"));
}
