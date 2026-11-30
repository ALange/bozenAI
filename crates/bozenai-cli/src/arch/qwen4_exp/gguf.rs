//! GGUF (llama.cpp arch `qwen4exp`) -> the Qwen3.8-Flash-Next checkpoint layout this architecture's loaders read.
//! Inverts llama.cpp's converter (conversion/qwen4exp.py on top of the Qwen3.5 linear-attention base):
//! - names: `blk.N.*`, `output_hc_*`, `nextn.*`, `per_layer_token_embd` back to `language_model.model.*` / `mtp.*`;
//! - merged weights split again: `attn_qkv_gate` = [qkv; z], `ssm_beta_alpha` = [b; a],
//!   `hc_{attn,ffn}_down_inject` = [down; inject], `ffn_gate_up_exps` = [gate; up];
//!   indexer `q_proj` + `k_proj` concatenated back into `index_qk_proj`; MTP `eh_proj` = [fc_embedding | fc_hidden] split by columns;
//! - V-head order, -exp(A_log) and conv1d layout inverted as for qwen35;
//! - norms: llama.cpp stores (1 + w); this architecture's kernels apply (1 + w) themselves and read raw w, so 1 is
//!   subtracted from every norm except `linear_attn.norm` (unshifted in both);
//! - the PLE n-gram table is re-split into the 128 equal shards the engine addresses (it derives the shard
//!   boundaries itself from the padded row count; the hash constants are recomputed by the engine, not read).
//! Bit widths follow the oQ6e layout the kernels were validated on (per-family majority choice).
use crate::gguf_convert::{col_slice, decode, row_slice, tensor, unreorder_v_cols, unreorder_v_rows, Enc, Out, Plan};
use weights::gguf::Gguf;

const Q6: Enc = Enc::Quant { bits: 6, gs: 64 };
const Q6G128: Enc = Enc::Quant { bits: 6, gs: 128 };
const Q8: Enc = Enc::Quant { bits: 8, gs: 64 };
const Q8G128: Enc = Enc::Quant { bits: 8, gs: 128 };
const Q6G32: Enc = Enc::Quant { bits: 6, gs: 32 };

fn copy(g: &Gguf, src: &str, out: &str, enc: Enc) -> Result<Out, String> {
    let shape = tensor(g, src)?.shape.clone();
    let s = src.to_string();
    Ok(Out { name: out.into(), shape, enc, build: Box::new(move |g| decode(g, &s)) })
}

/// A norm: llama.cpp's (1 + w) back to raw w, flattened to 1-D.
fn norm(g: &Gguf, src: &str, out: &str) -> Result<Out, String> {
    let n: usize = tensor(g, src)?.shape.iter().product();
    let s = src.to_string();
    Ok(Out { name: out.into(), shape: vec![n], enc: Enc::Bf16, build: Box::new(move |g| Ok(decode(g, &s)?.iter().map(|v| v - 1.0).collect())) })
}

/// Rows `r0..r1` of `src` (a [rows][cols] matrix).
fn rows(g: &Gguf, src: &str, r0: usize, r1: usize, out: &str, enc: Enc) -> Result<Out, String> {
    let cols = tensor(g, src)?.row_len();
    let s = src.to_string();
    Ok(Out { name: out.into(), shape: vec![r1 - r0, cols], enc, build: Box::new(move |g| Ok(row_slice(&decode(g, &s)?, cols, r0, r1))) })
}

pub fn plan(g: &Gguf) -> Result<Plan, String> {
    let a = "qwen4exp";
    let u = |k: &str| g.u64(&format!("{a}.{k}")).map(|v| v as usize);
    let blocks = u("block_count")?;
    let n_mtp = u("nextn_predict_layers").unwrap_or(0);
    let layers = blocks - n_mtp;
    let interval = u("full_attention_interval").unwrap_or(4);
    let (nk, nv, dk) = (u("ssm.group_count")?, u("ssm.time_step_rank")?, u("ssm.state_size")?);
    let dv = u("ssm.inner_size")? / nv;
    let kconv = u("ssm.conv_kernel")?;
    let nvk = nv / nk.max(1);
    let reorder = nk != nv;
    let h = u("embedding_length")?;
    let (qk_rows, qkv_rows) = (2 * nk * dk, 2 * nk * dk + nv * dv);
    let ple_layers: Vec<usize> = g.get(&format!("{a}.ple.layers")).and_then(|v| v.as_arr())
        .map(|x| x.iter().filter_map(|v| v.as_u64()).map(|v| v as usize).collect()).unwrap_or_default();
    let has = |n: &str| g.tensors.contains_key(n);
    let mut outs: Vec<Out> = Vec::new();
    let mut notes = Vec::new();
    let mut over = serde_json::Map::new();
    let mut q = |name: &str, enc: &Enc| if let Enc::Quant { bits, gs } = enc { if (*bits, *gs) != (6, 64) {
        over.insert(name.to_string(), serde_json::json!({"bits": bits, "group_size": gs}));
    } };
    let mut push = |o: Out, outs: &mut Vec<Out>| { q(&o.name, &o.enc); outs.push(o); };

    push(copy(g, "token_embd.weight", "language_model.model.embed_tokens", Q8)?, &mut outs);
    if has("output.weight") { push(copy(g, "output.weight", "language_model.lm_head", Q8)?, &mut outs); }
    else { notes.push("tied embeddings: lm_head is a copy of the embedding".into());
           push(copy(g, "token_embd.weight", "language_model.lm_head", Q8)?, &mut outs); }
    outs.push(norm(g, "output_hc_norm.weight", "language_model.model.hyper_connection_mixer.hc_norm.weight")?);
    push(copy(g, "output_hc_down.weight", "language_model.model.hyper_connection_mixer.input_mix_weight_down", Q6)?, &mut outs);
    push(copy(g, "output_hc_up.weight", "language_model.model.hyper_connection_mixer.input_mix_weight_up", Q6)?, &mut outs);

    if n_mtp == 0 { notes.push("this GGUF has no MTP head: generation runs without speculative decoding".into()); }
    for l in 0..layers + n_mtp.min(1) {
        let mtp = l >= layers;
        let b = format!("blk.{l}");
        let pre = if mtp { "mtp.layers.0".to_string() } else { format!("language_model.model.layers.{l}") };
        let linear = !mtp && (l + 1) % interval != 0;
        // hyper-connections around attention and MLP
        for (gk, hk) in [("hc_attn", "attn_hyper_connection"), ("hc_ffn", "mlp_hyper_connection")] {
            let hp = format!("{pre}.{hk}");
            outs.push(norm(g, &format!("{b}.{gk}_norm.weight"), &format!("{hp}.hc_norm.weight"))?);
            push(copy(g, &format!("{b}.{gk}_up.weight"), &format!("{hp}.input_mix_weight_up"), Q6)?, &mut outs);
            let merged = format!("{b}.{gk}_down_inject.weight");
            if has(&merged) {
                let lr = tensor(g, &format!("{b}.{gk}_up.weight"))?.row_len();
                let total = tensor(g, &merged)?.shape[0];
                push(rows(g, &merged, 0, lr, &format!("{hp}.input_mix_weight_down"), Q6)?, &mut outs);
                push(rows(g, &merged, lr, total, &format!("{hp}.block_inject_weight"), Q6)?, &mut outs);
            } else {
                push(copy(g, &format!("{b}.{gk}_down.weight"), &format!("{hp}.input_mix_weight_down"), Q6)?, &mut outs);
                push(copy(g, &format!("{b}.{gk}_inject.weight"), &format!("{hp}.block_inject_weight"), Q6)?, &mut outs);
            }
        }
        // MoE
        let mp = format!("{pre}.mlp");
        outs.push(copy(g, &format!("{b}.ffn_gate_inp.weight"), &format!("{mp}.gate.weight"), Enc::Bf16)?);
        let gu = format!("{b}.ffn_gate_up_exps.weight");
        if has(&gu) {
            let t = tensor(g, &gu)?; let (e, f2, k) = (t.shape[0], t.shape[1], t.shape[2]);
            for (i, nm) in ["gate_proj", "up_proj"].into_iter().enumerate() {
                let s = gu.clone();
                push(Out { name: format!("{mp}.switch_mlp.{nm}"), shape: vec![e, f2 / 2, k], enc: Q6, build: Box::new(move |g| {
                    let x = decode(g, &s)?; let per = f2 * k; let half = f2 / 2 * k;
                    Ok((0..e).flat_map(|ei| x[ei * per + i * half..ei * per + (i + 1) * half].to_vec()).collect())
                }) }, &mut outs);
            }
        } else {
            push(copy(g, &format!("{b}.ffn_gate_exps.weight"), &format!("{mp}.switch_mlp.gate_proj"), Q6)?, &mut outs);
            push(copy(g, &format!("{b}.ffn_up_exps.weight"), &format!("{mp}.switch_mlp.up_proj"), Q6)?, &mut outs);
        }
        push(copy(g, &format!("{b}.ffn_down_exps.weight"), &format!("{mp}.switch_mlp.down_proj"), Q6)?, &mut outs);
        for (gn, hn) in [("ffn_gate_shexp", "gate_proj"), ("ffn_up_shexp", "up_proj"), ("ffn_down_shexp", "down_proj")] {
            push(copy(g, &format!("{b}.{gn}.weight"), &format!("{mp}.shared_expert.{hn}"), Q8G128)?, &mut outs);
        }
        let sg = format!("{b}.ffn_gate_inp_shexp.weight");
        let sgn: usize = tensor(g, &sg)?.shape.iter().product();
        push(Out { name: format!("{mp}.shared_expert_gate"), shape: vec![1, sgn], enc: Q8, build: Box::new(move |g| decode(g, &sg)) }, &mut outs);

        if linear {
            let la = format!("{pre}.linear_attn");
            let merged = format!("{b}.attn_qkv_gate.weight");
            let (src_qkv, src_z, z_off) = if has(&merged) { (merged.clone(), merged, qkv_rows) }
                                          else { (format!("{b}.attn_qkv.weight"), format!("{b}.attn_gate.weight"), 0) };
            push(Out { name: format!("{la}.in_proj_qkv"), shape: vec![qkv_rows, h], enc: Q6, build: Box::new(move |g| {
                let x = row_slice(&decode(g, &src_qkv)?, h, 0, qkv_rows);
                if !reorder { return Ok(x); }
                let mut y = x[..qk_rows * h].to_vec();
                y.extend(unreorder_v_rows(&x[qk_rows * h..], h, nk, nvk, dv));
                Ok(y)
            }) }, &mut outs);
            push(Out { name: format!("{la}.in_proj_z"), shape: vec![nv * dv, h], enc: Q6, build: Box::new(move |g| {
                let x = row_slice(&decode(g, &src_z)?, h, z_off, z_off + nv * dv);
                Ok(if reorder { unreorder_v_rows(&x, h, nk, nvk, dv) } else { x })
            }) }, &mut outs);
            let mba = format!("{b}.ssm_beta_alpha.weight");
            for (i, (sep, hn)) in [("ssm_beta", "in_proj_b"), ("ssm_alpha", "in_proj_a")].into_iter().enumerate() {
                let (src, off) = if has(&mba) { (mba.clone(), i * nv) } else { (format!("{b}.{sep}.weight"), 0) };
                push(Out { name: format!("{la}.{hn}"), shape: vec![nv, h], enc: Q6, build: Box::new(move |g| {
                    let x = row_slice(&decode(g, &src)?, h, off, off + nv);
                    Ok(if reorder { unreorder_v_rows(&x, h, nk, nvk, 1) } else { x })
                }) }, &mut outs);
            }
            let so = format!("{b}.ssm_out.weight");
            push(Out { name: format!("{la}.out_proj"), shape: vec![h, nv * dv], enc: Q6G128, build: Box::new(move |g| {
                let x = decode(g, &so)?;
                Ok(if reorder { unreorder_v_cols(&x, h, nk, nvk, dv) } else { x })
            }) }, &mut outs);
            let sc = format!("{b}.ssm_conv1d.weight");
            outs.push(Out { name: format!("{la}.conv1d.weight"), shape: vec![qkv_rows, kconv, 1], enc: Enc::Bf16, build: Box::new(move |g| {
                let x = decode(g, &sc)?;
                if !reorder { return Ok(x); }
                let mut y = x[..qk_rows * kconv].to_vec();
                y.extend(unreorder_v_rows(&x[qk_rows * kconv..], kconv, nk, nvk, dv));
                Ok(y)
            }) });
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
            outs.push(copy(g, &format!("{b}.ssm_norm.weight"), &format!("{la}.norm.weight"), Enc::Bf16)?);
        } else {
            let sa = format!("{pre}.self_attn");
            for (gn, hn) in [("attn_q", "q_proj"), ("attn_k", "k_proj"), ("attn_v", "v_proj"), ("attn_output", "o_proj")] {
                push(copy(g, &format!("{b}.{gn}.weight"), &format!("{sa}.{hn}"), Q6)?, &mut outs);
            }
            outs.push(norm(g, &format!("{b}.attn_q_norm.weight"), &format!("{sa}.q_norm.weight"))?);
            outs.push(norm(g, &format!("{b}.attn_k_norm.weight"), &format!("{sa}.k_norm.weight"))?);
            let (iq, ik) = (format!("{b}.indexer.q_proj.weight"), format!("{b}.indexer.k_proj.weight"));
            let (tq, tk) = (tensor(g, &iq)?.clone(), tensor(g, &ik)?.clone());
            push(Out { name: format!("{sa}.indexer.index_qk_proj"), shape: vec![tq.shape[0] + tk.shape[0], tq.row_len()], enc: Q6,
                       build: Box::new(move |g| { let mut x = decode(g, &iq)?; x.extend(decode(g, &ik)?); Ok(x) }) }, &mut outs);
            outs.push(norm(g, &format!("{b}.indexer.q_norm.weight"), &format!("{sa}.indexer.q_layernorm.weight"))?);
            outs.push(norm(g, &format!("{b}.indexer.k_norm.weight"), &format!("{sa}.indexer.k_layernorm.weight"))?);
        }
        if !mtp && ple_layers.contains(&l) {
            let pp = format!("{pre}.ple");
            push(copy(g, &format!("{b}.ple_key.weight"), &format!("{pp}.key_proj"), Q6)?, &mut outs);
            push(copy(g, &format!("{b}.ple_value.weight"), &format!("{pp}.value_proj"), Q6)?, &mut outs);
            for nm in ["key", "query", "conv"] { outs.push(norm(g, &format!("{b}.ple_norm_{nm}.weight"), &format!("{pp}.norm_{nm}.weight"))?); }
            let c = format!("{b}.ple_conv1d.weight");
            let ct = tensor(g, &c)?.clone();
            outs.push(Out { name: format!("{pp}.conv1d.weight"), shape: vec![ct.shape[0], ct.row_len(), 1], enc: Enc::Bf16, build: Box::new(move |g| decode(g, &c)) });
            // the n-gram table: 128 equal shards over the row count padded to a multiple of 128, decoded shard by shard
            let tname = "per_layer_token_embd.weight".to_string();
            let t = tensor(g, &tname).map_err(|e| format!("{e} (a PLE-less GGUF exported with --no-ple is not supported)"))?.clone();
            let (total, rd) = (t.shape[0], t.row_len());
            let per = total.div_ceil(128);
            for sh in 0..128 {
                let (r0, r1) = ((sh * per).min(total), ((sh + 1) * per).min(total));
                let tn = tname.clone();
                push(Out { name: format!("{pp}.ple_embedding.ngram_embedding.shards.{sh}"), shape: vec![per, rd], enc: Q6G32, build: Box::new(move |g| {
                    let t = tensor(g, &tn)?;
                    let mut y = vec![0f32; per * rd];
                    if r1 > r0 { g.rows_f32(t, r0, r1, &mut y[..(r1 - r0) * rd]); }
                    Ok(y)
                }) }, &mut outs);
            }
        }
    }
    if n_mtp > 0 {
        let b = format!("blk.{layers}");
        let eh = format!("{b}.nextn.eh_proj.weight");
        let t = tensor(g, &eh)?.clone();
        let (rows_, cols) = (t.shape[0], t.row_len());
        let ce = tensor(g, &format!("{b}.nextn.enorm.weight"))?.shape.iter().product::<usize>();
        for (nm, c0, c1) in [("fc_embedding", 0, ce), ("fc_hidden", ce, cols)] {
            let s = eh.clone();
            push(Out { name: format!("mtp.{nm}"), shape: vec![rows_, c1 - c0], enc: Q6, build: Box::new(move |g| Ok(col_slice(&decode(g, &s)?, rows_, cols, c0, c1))) }, &mut outs);
        }
        outs.push(norm(g, &format!("{b}.nextn.enorm.weight"), "mtp.pre_fc_norm_embedding.weight")?);
        outs.push(norm(g, &format!("{b}.nextn.hnorm.weight"), "mtp.pre_fc_norm_hidden.weight")?);
        outs.push(norm(g, &format!("{b}.nextn.hc_head_norm.weight"), "mtp.hyper_connection_mixer.hc_norm.weight")?);
        push(copy(g, &format!("{b}.nextn.hc_head_down.weight"), "mtp.hyper_connection_mixer.input_mix_weight_down", Q6)?, &mut outs);
        push(copy(g, &format!("{b}.nextn.hc_head_up.weight"), "mtp.hyper_connection_mixer.input_mix_weight_up", Q6)?, &mut outs);
    }
    let mut quant = serde_json::Map::new();
    quant.insert("group_size".into(), serde_json::json!(64)); quant.insert("bits".into(), serde_json::json!(6)); quant.insert("mode".into(), serde_json::json!("affine"));
    quant.extend(over);
    let config = serde_json::json!({
        "architectures": ["Qwen4ExpForConditionalGeneration"],
        "model_type": "qwen4_exp",
        "tie_word_embeddings": false,
        "quantization": quant,
        "text_config": { "model_type": "qwen4_exp_text", "hidden_size": h, "num_hidden_layers": layers, "mtp_num_hidden_layers": n_mtp,
                         "vocab_size": tensor(g, "token_embd.weight")?.shape[0] },
    });
    Ok(Plan { outs, config, notes })
}
