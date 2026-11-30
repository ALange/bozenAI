//! GGUF (llama.cpp arch `qwen35`) -> the Qwen3.8-27B checkpoint layout this architecture's `Model::load` reads.
//! Inverts llama.cpp's converter (conversion/qwen.py `Qwen3_5TextModel` + `Qwen3NextModel`):
//! - names: `blk.N.*` / `token_embd` / `output*` / `nextn.*` back to `language_model.model.layers.N.*` / `mtp.*`;
//! - merged linear-attention weights `attn_qkv_gate` = [qkv; z] and `ssm_beta_alpha` = [b; a] split again;
//! - V-head order: tiled back to grouped-by-key-head (qkv V rows, z, b, a, A_log, dt_bias, conv1d V channels,
//!   out_proj columns);
//! - `ssm_a` = -exp(A_log) back to A_log; conv1d [C, K] back to [C, K, 1].
//! Norm weights need no change: llama.cpp stores (1 + w) exactly like this engine's MLX-format checkpoints
//! (`linear_attn.norm` is unshifted in both).
use crate::gguf_convert::{decode, row_slice, tensor, unreorder_v_cols, unreorder_v_rows, Enc, Out, Plan};
use weights::gguf::Gguf;

const Q4: Enc = Enc::Quant { bits: 4, gs: 64 };
/// Target encoding of the projections. 4-bit g64 is what the fast kernels need; `BOZEN_GGUF_QBITS=8` (dev) writes
/// 8-bit instead, to measure how much of a lossy GGUF's error comes from the re-quantization itself.
fn qenc() -> Enc { match std::env::var("BOZEN_GGUF_QBITS").ok().and_then(|v| v.parse::<u32>().ok()) { Some(b @ (6 | 8)) => Enc::Quant { bits: b, gs: 64 }, _ => Q4 } }

struct Dims { h: usize, layers: usize, interval: usize, nk: usize, nv: usize, dk: usize, dv: usize, kconv: usize }

fn dims(g: &Gguf) -> Result<Dims, String> {
    let a = "qwen35";
    let u = |k: &str| g.u64(&format!("{a}.{k}")).map(|v| v as usize);
    let blocks = u("block_count")?;
    let nextn = u("nextn_predict_layers").unwrap_or(0);
    let nv = u("ssm.time_step_rank")?;
    Ok(Dims {
        h: u("embedding_length")?, layers: blocks - nextn, interval: u("full_attention_interval").unwrap_or(4),
        nk: u("ssm.group_count")?, nv, dk: u("ssm.state_size")?, dv: u("ssm.inner_size")? / nv, kconv: u("ssm.conv_kernel")?,
    })
}

/// A plain 2-D tensor copied through (optionally quantized).
fn plain(name: &str, out: &str, g: &Gguf, enc: Enc) -> Result<Out, String> {
    let shape = tensor(g, name)?.shape.clone();
    let n = name.to_string();
    Ok(Out { name: out.into(), shape, enc, build: Box::new(move |g| decode(g, &n)) })
}

pub fn plan(g: &Gguf) -> Result<Plan, String> {
    let d = dims(g)?;
    let (nk, nv, dk, dv) = (d.nk, d.nv, d.dk, d.dv);
    let nvk = nv / nk.max(1);
    let reorder = nk != nv;
    let qk_rows = 2 * nk * dk;
    let qkv_rows = qk_rows + nv * dv;
    let mut outs: Vec<Out> = Vec::new();
    let mut notes = Vec::new();
    let has = |n: &str| g.tensors.contains_key(n);

    let embd = tensor(g, "token_embd.weight")?;
    let vocab = embd.shape[0];
    outs.push(plain("token_embd.weight", "language_model.model.embed_tokens", g, qenc())?);
    if has("output.weight") { outs.push(plain("output.weight", "language_model.lm_head", g, qenc())?); }
    else { notes.push("no separate output.weight (tied embeddings): lm_head is a copy of the embedding".into());
           outs.push(plain("token_embd.weight", "language_model.lm_head", g, qenc())?); }
    outs.push(plain("output_norm.weight", "language_model.model.norm.weight", g, Enc::Bf16)?);

    // the decoder layers, then the MTP layer (index `layers`) with its own names
    let n_mtp = g.u64("qwen35.nextn_predict_layers").unwrap_or(0) as usize;
    if n_mtp == 0 { notes.push("this GGUF has no MTP head (exported with --no-mtp?): generation runs without speculative decoding".into()); }
    for l in 0..d.layers + n_mtp.min(1) {
        let mtp = l >= d.layers;
        let b = format!("blk.{l}");
        let pre = if mtp { "mtp.layers.0".to_string() } else { format!("language_model.model.layers.{l}") };
        let linear = !mtp && (l + 1) % d.interval != 0;
        // MTP tensors stay bf16 (the engine re-quantizes its head itself)
        let enc = |q: bool| if q && !mtp { qenc() } else { Enc::Bf16 };
        outs.push(plain(&format!("{b}.attn_norm.weight"), &format!("{pre}.input_layernorm.weight"), g, Enc::Bf16)?);
        outs.push(plain(&format!("{b}.post_attention_norm.weight"), &format!("{pre}.post_attention_layernorm.weight"), g, Enc::Bf16)?);
        for (gn, hn) in [("ffn_gate", "gate_proj"), ("ffn_up", "up_proj"), ("ffn_down", "down_proj")] {
            let p = format!("{pre}.mlp.{hn}");
            outs.push(plain(&format!("{b}.{gn}.weight"), &if mtp { format!("{p}.weight") } else { p }, g, enc(true))?);
        }
        if !linear {
            for (gn, hn) in [("attn_q", "q_proj"), ("attn_k", "k_proj"), ("attn_v", "v_proj"), ("attn_output", "o_proj")] {
                let p = format!("{pre}.self_attn.{hn}");
                outs.push(plain(&format!("{b}.{gn}.weight"), &if mtp { format!("{p}.weight") } else { p }, g, enc(true))?);
            }
            outs.push(plain(&format!("{b}.attn_q_norm.weight"), &format!("{pre}.self_attn.q_norm.weight"), g, Enc::Bf16)?);
            outs.push(plain(&format!("{b}.attn_k_norm.weight"), &format!("{pre}.self_attn.k_norm.weight"), g, Enc::Bf16)?);
            continue;
        }
        let la = format!("{pre}.linear_attn");
        // in_proj_qkv / in_proj_z: separate, or merged as attn_qkv_gate = [qkv; z]
        let merged = format!("{b}.attn_qkv_gate.weight");
        let (src_qkv, src_z, z_off) = if has(&merged) { (merged.clone(), merged, qkv_rows) }
                                      else { (format!("{b}.attn_qkv.weight"), format!("{b}.attn_gate.weight"), 0) };
        let h = d.h;
        outs.push(Out { name: format!("{la}.in_proj_qkv"), shape: vec![qkv_rows, h], enc: qenc(), build: Box::new(move |g| {
            let x = row_slice(&decode(g, &src_qkv)?, h, 0, qkv_rows);
            if !reorder { return Ok(x); }
            let mut y = x[..qk_rows * h].to_vec();
            y.extend(unreorder_v_rows(&x[qk_rows * h..], h, nk, nvk, dv));
            Ok(y)
        }) });
        outs.push(Out { name: format!("{la}.in_proj_z"), shape: vec![nv * dv, h], enc: qenc(), build: Box::new(move |g| {
            let x = row_slice(&decode(g, &src_z)?, h, z_off, z_off + nv * dv);
            Ok(if reorder { unreorder_v_rows(&x, h, nk, nvk, dv) } else { x })
        }) });
        // in_proj_b / in_proj_a: separate (ssm_beta / ssm_alpha), or merged as ssm_beta_alpha = [b; a]
        let mba = format!("{b}.ssm_beta_alpha.weight");
        for (i, (sep, hn)) in [("ssm_beta", "in_proj_b"), ("ssm_alpha", "in_proj_a")].into_iter().enumerate() {
            let (src, off) = if has(&mba) { (mba.clone(), i * nv) } else { (format!("{b}.{sep}.weight"), 0) };
            outs.push(Out { name: format!("{la}.{hn}"), shape: vec![nv, h], enc: qenc(), build: Box::new(move |g| {
                let x = row_slice(&decode(g, &src)?, h, off, off + nv);
                Ok(if reorder { unreorder_v_rows(&x, h, nk, nvk, 1) } else { x })
            }) });
        }
        // out_proj [H, nv*dv]: V order on the columns
        let so = format!("{b}.ssm_out.weight");
        outs.push(Out { name: format!("{la}.out_proj"), shape: vec![h, nv * dv], enc: qenc(), build: Box::new(move |g| {
            let x = decode(g, &so)?;
            Ok(if reorder { unreorder_v_cols(&x, h, nk, nvk, dv) } else { x })
        }) });
        // conv1d: GGUF [C, K] (V channels tiled) -> MLX [C, K, 1]
        let sc = format!("{b}.ssm_conv1d.weight");
        let (cch, kc) = (qkv_rows, d.kconv);
        outs.push(Out { name: format!("{la}.conv1d.weight"), shape: vec![cch, kc, 1], enc: Enc::Bf16, build: Box::new(move |g| {
            let x = decode(g, &sc)?;
            if !reorder { return Ok(x); }
            let mut y = x[..qk_rows * kc].to_vec();
            y.extend(unreorder_v_rows(&x[qk_rows * kc..], kc, nk, nvk, dv));
            Ok(y)
        }) });
        // A_log = ln(-ssm_a); dt_bias; both per V head
        let sa = format!("{b}.ssm_a");
        outs.push(Out { name: format!("{la}.A_log"), shape: vec![nv], enc: Enc::Bf16, build: Box::new(move |g| {
            let x: Vec<f32> = decode(g, &sa)?.iter().map(|&a| (-a).ln()).collect();
            Ok(if reorder { unreorder_v_rows(&x, 1, nk, nvk, 1) } else { x })
        }) });
        let sdt = format!("{b}.ssm_dt.bias");
        outs.push(Out { name: format!("{la}.dt_bias"), shape: vec![nv], enc: Enc::Bf16, build: Box::new(move |g| {
            let x = decode(g, &sdt)?;
            Ok(if reorder { unreorder_v_rows(&x, 1, nk, nvk, 1) } else { x })
        }) });
        outs.push(plain(&format!("{b}.ssm_norm.weight"), &format!("{la}.norm.weight"), g, Enc::Bf16)?);
    }
    if n_mtp > 0 {
        let b = format!("blk.{}", d.layers);
        outs.push(plain(&format!("{b}.nextn.eh_proj.weight"), "mtp.fc.weight", g, Enc::Bf16)?);
        outs.push(plain(&format!("{b}.nextn.enorm.weight"), "mtp.pre_fc_norm_embedding.weight", g, Enc::Bf16)?);
        outs.push(plain(&format!("{b}.nextn.hnorm.weight"), "mtp.pre_fc_norm_hidden.weight", g, Enc::Bf16)?);
        outs.push(plain(&format!("{b}.nextn.shared_head_norm.weight"), "mtp.norm.weight", g, Enc::Bf16)?);
    }

    // config.json: the fields `config::qwen35_shape_ok`, `Qcfg` and the model code read
    let a = "qwen35";
    let u = |k: &str| g.u64(&format!("{a}.{k}")).ok();
    let layer_types: Vec<&str> = (0..d.layers).map(|l| if (l + 1) % d.interval != 0 { "linear_attention" } else { "full_attention" }).collect();
    let config = serde_json::json!({
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5",
        "tie_word_embeddings": false,
        "quantization": {"group_size": 64, "bits": match qenc() { Enc::Quant { bits, .. } => bits, _ => 4 }},
        "text_config": {
            "model_type": "qwen3_5_text",
            "hidden_size": d.h, "num_hidden_layers": d.layers, "layer_types": layer_types,
            "num_attention_heads": u("attention.head_count"), "num_key_value_heads": u("attention.head_count_kv"),
            "head_dim": u("attention.key_length"),
            "linear_num_key_heads": nk, "linear_num_value_heads": nv, "linear_key_head_dim": dk, "linear_value_head_dim": dv,
            "linear_conv_kernel_dim": d.kconv, "full_attention_interval": d.interval,
            "intermediate_size": u("feed_forward_length"), "vocab_size": vocab,
            "rms_norm_eps": g.f64(&format!("{a}.attention.layer_norm_rms_epsilon")).ok(),
            "rope_theta": g.f64(&format!("{a}.rope.freq_base")).ok(),
            "max_position_embeddings": u("context_length"),
            "mtp_num_hidden_layers": n_mtp, "tie_word_embeddings": false,
        },
    });
    Ok(Plan { outs, config, notes })
}
