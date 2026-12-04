//! Geometry gate for `qwen4_moe` checkpoints.
//!
//! This architecture's kernels are specialised for the Qwen4-35B-A3B geometry (the constants live next to the code that
//! uses them: `hc::H`, `moe::{E, TK, SI}`, `gdn::HV`, `attn::NQ`, `model::LAYERS`). `check` returns `Ok(true)` for exactly
//! that geometry, `Ok(false)` for the Flash Next geometry (a renamed `qwen4_exp`, served by the Flash engine) and an error
//! naming every mismatching field for anything else, so a checkpoint is refused rather than run wrong.
use serde_json::Value;

/// (config key, value the kernels need, default when the key is absent)
const WANT: &[(&str, usize, Option<usize>)] = &[
    ("hidden_size", 2048, None), ("num_hidden_layers", 40, None), ("num_attention_heads", 16, None), ("num_key_value_heads", 2, None),
    ("head_dim", 256, Some(256)), ("linear_num_key_heads", 16, None), ("linear_num_value_heads", 32, None),
    ("linear_key_head_dim", 128, Some(128)), ("linear_value_head_dim", 128, Some(128)), ("linear_conv_kernel_dim", 4, Some(4)),
    ("hc_count", 4, Some(4)), ("hc_lowrank", 256, None), ("indexer_n_heads", 4, None), ("indexer_head_dim", 128, None),
    ("indexer_kv_heads", 1, Some(1)), ("indexer_budget", 2048, Some(2048)), ("indexer_compress_ratio", 4, Some(4)),
    ("num_experts", 256, None), ("num_experts_per_tok", 8, None), ("moe_intermediate_size", 512, None), ("shared_expert_intermediate_size", 512, None),
    ("ple_embed_dim", 2048, None), ("heads_per_ngram", 8, Some(8)), ("ngram_size", 3, Some(3)), ("split_ngram_parts", 128, Some(128)), ("vocab_size", 248320, None),
];

pub fn check(c: &Value) -> Result<bool, String> {
    let t = if c["text_config"].is_object() { &c["text_config"] } else { c };
    if t["hidden_size"].as_u64() == Some(2560) { return Ok(false); }
    let mut bad: Vec<String> = Vec::new();
    for &(k, want, def) in WANT {
        let got = t[k].as_u64().map(|v| v as usize).or(def);
        if got != Some(want) { bad.push(format!("{k} = {} (kernels need {want})", got.map(|v| v.to_string()).unwrap_or("missing".into()))); }
    }
    let partial = t["rope_parameters"]["partial_rotary_factor"].as_f64().or(t["partial_rotary_factor"].as_f64()).unwrap_or(0.25);
    if (partial - 0.25).abs() > 1e-9 { bad.push(format!("partial_rotary_factor = {partial} (kernels need 0.25)")); }
    // the layer pattern: every 4th layer is attention (QSA-indexed), the rest gated delta net
    if let Some(lt) = t["layer_types"].as_array() {
        let ok = lt.len() == 40 && lt.iter().enumerate().all(|(i, v)| v.as_str() == Some(if i % 4 == 3 { "full_attention" } else { "linear_attention" }));
        if !ok { bad.push("layer_types is not (3 x linear_attention, full_attention) x 10".into()); }
    }
    if t["ple_layer_ids"].as_array().is_some_and(|a| a.len() != 1) { bad.push("ple_layer_ids must name one layer".into()); }
    if bad.is_empty() { Ok(true) } else { Err(bad.join("; ")) }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn a3b() -> Value {
        serde_json::json!({"model_type": "qwen4_moe", "text_config": {"hidden_size": 2048, "num_hidden_layers": 40, "num_attention_heads": 16, "num_key_value_heads": 2,
            "linear_num_key_heads": 16, "linear_num_value_heads": 32, "hc_lowrank": 256, "indexer_n_heads": 4, "indexer_head_dim": 128, "num_experts": 256,
            "num_experts_per_tok": 8, "moe_intermediate_size": 512, "shared_expert_intermediate_size": 512, "ple_embed_dim": 2048, "vocab_size": 248320,
            "partial_rotary_factor": 0.25, "rope_parameters": {"partial_rotary_factor": 0.25}}})
    }
    #[test]
    fn accepts_35b_a3b_and_names_mismatches() {
        assert_eq!(check(&a3b()), Ok(true));
        let mut w = a3b(); w["text_config"]["num_experts"] = 512.into(); w["text_config"]["hidden_size"] = 3072.into();
        let e = check(&w).unwrap_err();
        assert!(e.contains("num_experts = 512") && e.contains("hidden_size = 3072"), "{e}");
        let mut flash = a3b(); flash["text_config"]["hidden_size"] = 2560.into();
        assert_eq!(check(&flash), Ok(false));
        assert!(check(&serde_json::json!({"model_type": "qwen4_moe"})).is_err());
    }
}
