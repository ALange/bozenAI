//! Model dimensions of a Qwen4 (dense) checkpoint, read from `config.json`.
//!
//! The kernels of this architecture are specialised for one block geometry (hidden 2560, 24/2 attention heads of 256, GDN
//! 16/48 x 128, hyper-connections 4 x 320, QSA indexer 4 x 128 over blocks of 4); the *depth*, vocabulary, MLP width and
//! the layer order are free. `Dims::from_config` refuses (naming every mismatching field) a checkpoint outside that envelope
//! rather than running wrong.
use serde_json::Value;
use std::sync::OnceLock;

#[derive(Debug, Clone, PartialEq)]
pub struct Dims {
    pub layers: usize,
    pub vocab: usize,
    /// dense SwiGLU MLP width
    pub inter: usize,
    /// per layer: true = QSA-indexed attention, false = gated delta net
    pub is_attn: Vec<bool>,
    /// per layer: index among the layers of its own kind (GDN state / KV cache slot)
    pub kind_idx: Vec<usize>,
    pub n_gdn: usize,
    pub n_attn: usize,
    pub rope_theta: f32,
    /// GDN output gate: silu(z) (true) or sigmoid(z) (`output_gate_type`, else `hidden_act`)
    pub gdn_gate_silu: bool,
    pub eos: Vec<u32>,
}

/// Fixed block geometry the kernels implement (see the module doc).
pub const HIDDEN: usize = 2560;
pub const NQ: usize = 24;
pub const NKV: usize = 2;
pub const HEAD_DIM: usize = 256;
pub const LIN_KEY_HEADS: usize = 16;
pub const LIN_VAL_HEADS: usize = 48;
pub const LIN_HEAD_DIM: usize = 128;
pub const HC_COUNT: usize = 4;
pub const HC_LOWRANK: usize = 320;
pub const IDX_HEADS: usize = 4;
pub const IDX_DIM: usize = 128;
pub const IDX_BUDGET: usize = 2048;
pub const IDX_RATIO: usize = 4;

impl Dims {
    pub fn from_config(c: &Value) -> Result<Dims, String> {
        let t = if c["text_config"].is_object() { &c["text_config"] } else { c };
        let n = |k: &str| t[k].as_u64().map(|v| v as usize);
        let mut bad: Vec<String> = Vec::new();
        let mut want = |k: &str, w: usize, def: Option<usize>| {
            let got = n(k).or(def);
            if got != Some(w) { bad.push(format!("{k} = {} (kernels need {w})", got.map(|v| v.to_string()).unwrap_or("missing".into()))); }
        };
        want("hidden_size", HIDDEN, None);
        want("num_attention_heads", NQ, None);
        want("num_key_value_heads", NKV, None);
        want("head_dim", HEAD_DIM, Some(256));
        want("linear_num_key_heads", LIN_KEY_HEADS, None);
        want("linear_num_value_heads", LIN_VAL_HEADS, None);
        want("linear_key_head_dim", LIN_HEAD_DIM, Some(128));
        want("linear_value_head_dim", LIN_HEAD_DIM, Some(128));
        want("linear_conv_kernel_dim", 4, Some(4));
        want("hc_count", HC_COUNT, Some(4));
        want("hc_lowrank", HC_LOWRANK, Some(320));
        want("indexer_n_heads", IDX_HEADS, None);
        want("indexer_head_dim", IDX_DIM, None);
        want("indexer_kv_heads", 1, Some(1));
        want("indexer_budget", IDX_BUDGET, Some(2048));
        want("indexer_compress_ratio", IDX_RATIO, Some(4));
        let rp = &t["rope_parameters"];
        let partial = rp["partial_rotary_factor"].as_f64().unwrap_or(1.0);
        if (partial - 0.25).abs() > 1e-9 { bad.push(format!("rope partial_rotary_factor = {partial} (kernels need 0.25)")); }
        let rope_theta = rp["rope_theta"].as_f64().unwrap_or(1e7) as f32;
        if (rope_theta - 1e7).abs() > 1.0 { bad.push(format!("rope_theta = {rope_theta} (kernels need 1e7)")); }
        if t["hidden_act"].as_str().is_some_and(|a| a != "silu") { bad.push(format!("hidden_act = {} (the MLP kernels implement silu)", t["hidden_act"])); }
        let gate = t["output_gate_type"].as_str().or(t["hidden_act"].as_str()).unwrap_or("silu");
        if gate != "silu" && gate != "sigmoid" { bad.push(format!("output gate {gate} (silu or sigmoid)")); }
        let layers = n("num_hidden_layers").ok_or("num_hidden_layers missing")?;
        let vocab = n("vocab_size").or_else(|| c["vocab_size"].as_u64().map(|v| v as usize)).ok_or("vocab_size missing")?;
        let inter = n("intermediate_size").unwrap_or(12288);
        if inter == 0 || inter % 64 != 0 { bad.push(format!("intermediate_size = {inter} (must be a positive multiple of 64)")); }
        let is_attn: Vec<bool> = match t["layer_types"].as_array() {
            Some(a) => a.iter().map(|v| match v.as_str() { Some("linear_attention") => Ok(false), Some("indexed_attention") | Some("full_attention") => Ok(true), o => Err(format!("layer type {o:?}")) })
                .collect::<Result<_, _>>()?,
            None => { let iv = n("full_attention_interval").unwrap_or(4); (0..layers).map(|i| (i + 1) % iv == 0).collect() }
        };
        if is_attn.len() != layers { bad.push(format!("layer_types has {} entries for {layers} layers", is_attn.len())); }
        if !bad.is_empty() { return Err(format!("unsupported Qwen4 geometry: {}", bad.join("; "))); }
        let (mut g, mut a) = (0usize, 0usize);
        let kind_idx = is_attn.iter().map(|&x| if x { a += 1; a - 1 } else { g += 1; g - 1 }).collect();
        let mut eos: Vec<u32> = match &t["eos_token_id"] { Value::Number(x) => x.as_u64().map(|v| vec![v as u32]).unwrap_or_default(),
            Value::Array(v) => v.iter().filter_map(|x| x.as_u64().map(|v| v as u32)).collect(), _ => vec![] };
        for e in [248046u32, 248044] { if (e as usize) < vocab && !eos.contains(&e) { eos.push(e); } }
        Ok(Dims { layers, vocab, inter, is_attn, kind_idx, n_gdn: g, n_attn: a, rope_theta, gdn_gate_silu: gate == "silu", eos })
    }
    pub fn is_eos(&self, t: u32) -> bool { self.eos.contains(&t) }
}

static DIMS: OnceLock<Dims> = OnceLock::new();
/// Install the dimensions of the model this process serves (one model per process).
pub fn set(d: Dims) -> Result<(), String> {
    match DIMS.set(d.clone()) { Ok(()) => Ok(()), Err(_) => if *DIMS.get().unwrap() == d { Ok(()) } else { Err("a different Qwen4 model is already loaded in this process".into()) } }
}
/// The kernel set for the loaded model (applies the checkpoint's GDN output gate).
pub fn new_kernels(dev: metal_rt::Device) -> kernels::qwen4::Kernels { let mut k = kernels::qwen4::Kernels::new(dev); k.gdn_gate_silu = dims().gdn_gate_silu; k }
pub fn dims() -> &'static Dims { DIMS.get().expect("qwen4 dims not set (Model::load not called)") }

#[cfg(test)]
mod tests {
    use super::*;
    fn cfg() -> Value { serde_json::json!({"model_type": "qwen4", "text_config": {
        "hidden_size": 2560, "num_attention_heads": 24, "num_key_value_heads": 2, "head_dim": 256, "linear_num_key_heads": 16, "linear_num_value_heads": 48,
        "num_hidden_layers": 8, "vocab_size": 2048, "intermediate_size": 1024, "indexer_n_heads": 4, "indexer_head_dim": 128,
        "layer_types": ["linear_attention","linear_attention","linear_attention","full_attention","linear_attention","linear_attention","linear_attention","indexed_attention"],
        "rope_parameters": {"partial_rotary_factor": 0.25, "rope_theta": 1e7}}}) }
    #[test] fn accepts_flash_geometry() { let d = Dims::from_config(&cfg()).unwrap(); assert_eq!((d.n_gdn, d.n_attn), (6, 2)); assert_eq!(d.kind_idx[7], 1); assert_eq!(d.kind_idx[4], 3); }
    #[test] fn names_every_mismatch() {
        let mut c = cfg(); c["text_config"]["hidden_size"] = 5120.into(); c["text_config"]["indexer_n_heads"] = 16.into();
        let e = Dims::from_config(&c).unwrap_err(); assert!(e.contains("hidden_size = 5120") && e.contains("indexer_n_heads = 16"), "{e}");
    }
}
