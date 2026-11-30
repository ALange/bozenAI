"""Qwen3.5 layer-N reference probe: runs ONE decoder layer of stock mlx_vlm on the golden prompt and writes every
intermediate as raw float32 to <out>/<tag>.f32 (+ .shape text). Only that layer's tensors are loaded (a few hundred MB).

  PYTHONPATH=.../site-packages cpython-3.11/bin/python3 oracle/probe_qwen35.py <model_dir> <golden_dir> <prompt> <layer> <out_dir>
"""
import json, sys, os
import numpy as np
import mlx.core as mx
import mlx.nn as nn
from mlx_vlm.models.qwen3_5.gated_delta import gated_delta_update

model, golden, name, layer, out = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
os.makedirs(out, exist_ok=True)
idx = json.load(open(f"{model}/model.safetensors.index.json"))["weight_map"]
cfg = json.load(open(f"{model}/config.json"))["text_config"]
EPS = cfg["rms_norm_eps"]


def t(n):
    return mx.load(f"{model}/{idx[n]}")[n]


def save(tag, a):
    a = np.array(a.astype(mx.float32), copy=False)
    a.tofile(f"{out}/{tag}.f32")
    open(f"{out}/{tag}.shape", "w").write(",".join(str(d) for d in a.shape))


def lin(pre, x):
    return mx.quantized_matmul(x, t(pre + ".weight"), t(pre + ".scales"), t(pre + ".biases"), transpose=True)


def embed(ids):
    w = t("language_model.model.embed_tokens.weight")[ids]
    s = t("language_model.model.embed_tokens.scales")[ids]
    b = t("language_model.model.embed_tokens.biases")[ids]
    return mx.dequantize(w, s, b).astype(mx.bfloat16)


ids = mx.array(json.load(open(f"{golden}/{name}/meta.json"))["ids"])
# layer 0 runs on the embedding; deeper layers on the golden output of the layer below
if layer == 0:
    h = embed(ids)[None]                                 # [1, T, H]
else:
    h = mx.array(np.load(f"{golden}/{name}/layer_{layer - 1:02}.npy"))[None].astype(mx.bfloat16)
save("h0_in", h)

pre = f"language_model.model.layers.{layer}"
x = mx.fast.rms_norm(h, t(pre + ".input_layernorm.weight"), EPS)
save("ln1", x)
H = cfg["hidden_size"]

if (layer + 1) % cfg["full_attention_interval"] != 0:
    Hv, Dv = cfg["linear_num_value_heads"], cfg["linear_value_head_dim"]
    qkv = lin(pre + ".linear_attn.in_proj_qkv", x); save("qkv", qkv)
    z = lin(pre + ".linear_attn.in_proj_z", x); save("z", z)
    b = lin(pre + ".linear_attn.in_proj_b", x); save("b", b)
    a = lin(pre + ".linear_attn.in_proj_a", x); save("a", a)
    w = mx.conv1d(mx.concatenate([mx.zeros((1, 3, qkv.shape[-1]), dtype=x.dtype), qkv], axis=1), t(pre + ".linear_attn.conv1d.weight"), stride=1, padding=0, groups=int(qkv.shape[-1]))
    conv = nn.silu(w); save("conv_out", conv)
    kd = cfg["linear_num_key_heads"] * cfg["linear_key_head_dim"]
    q, k, v = [y.reshape(1, -1, h_, d) for y, h_, d in zip(mx.split(conv, [kd, 2 * kd], -1),
                [cfg["linear_num_key_heads"], cfg["linear_num_key_heads"], Hv], [cfg["linear_key_head_dim"]] * 2 + [Dv])]
    save("q_raw", q); save("k_raw", k)
    inv_scale = k.shape[-1] ** -0.5
    eps = 1e-6 / k.shape[-1]
    qn = (inv_scale ** 2) * mx.fast.rms_norm(q, None, eps)
    kn = inv_scale * mx.fast.rms_norm(k, None, eps)
    save("q_n", qn); save("k_n", kn)
    A_log = t(pre + ".linear_attn.A_log"); dt_bias = t(pre + ".linear_attn.dt_bias")
    g = mx.exp(-mx.exp(A_log.astype(mx.float32)) * nn.softplus(a + dt_bias)); save("g", g)
    beta = mx.sigmoid(b); save("beta", beta)
    st = mx.zeros((1, Hv, Dv, cfg["linear_key_head_dim"]), dtype=mx.float32)
    y, _ = gated_delta_update(qn, kn, v, a, b, A_log, dt_bias, state=st)
    save("y", y)
    nrm = mx.fast.rms_norm(y, t(pre + ".linear_attn.norm.weight"), EPS)
    gate = nn.silu(z.reshape(1, -1, Hv, Dv).astype(mx.float32))
    o = (gate * nrm.astype(mx.float32)).astype(y.dtype); save("gnorm", o)
    mix = lin(pre + ".linear_attn.out_proj", o.reshape(1, -1, Hv * Dv))
else:
    nq, nkv, hd = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
    qp = lin(pre + ".self_attn.q_proj", x); save("qproj", qp)
    q, gate = mx.split(qp.reshape(1, -1, nq, 2 * hd), 2, axis=-1)
    q = mx.fast.rms_norm(q, t(pre + ".self_attn.q_norm.weight"), EPS).transpose(0, 2, 1, 3); save("q_n", q)
    k = mx.fast.rms_norm(lin(pre + ".self_attn.k_proj", x).reshape(1, -1, nkv, hd), t(pre + ".self_attn.k_norm.weight"), EPS).transpose(0, 2, 1, 3)
    v = lin(pre + ".self_attn.v_proj", x).reshape(1, -1, nkv, hd).transpose(0, 2, 1, 3)
    save("k_n", k); save("vder", v)
    from mlx_vlm.models.rope_utils import MRoPERotaryEmbedding
    rot = MRoPERotaryEmbedding(int(hd * cfg["rope_parameters"]["partial_rotary_factor"]), max_position_embeddings=cfg["max_position_embeddings"],
                              base=cfg["rope_parameters"]["rope_theta"], mrope_section=cfg["rope_parameters"]["mrope_section"], style="interleaved")
    pos = mx.expand_dims(mx.arange(q.shape[2]), 0)
    pos = mx.tile(mx.expand_dims(pos, 0), (3, 1, 1))
    qr, kr = rot.apply_rotary(q, k, pos, unsqueeze_dim=1)
    save("qrot", qr); save("krot", kr)
    L = q.shape[2]
    mask = mx.full((L, L), -1e30, dtype=q.dtype)
    mask = mx.triu(mask, 1)[None, None]
    # reference: mlx_vlm base.scaled_dot_product_attention -> mx.fast.sdpa on the model dtype (bf16)
    o = mx.fast.scaled_dot_product_attention(qr, kr, v, scale=(hd ** -0.5), mask=mask)
    save("attn", o)
    og = o.transpose(0, 2, 1, 3).reshape(1, -1, nq * hd) * mx.sigmoid(gate.reshape(1, -1, nq * hd))
    save("gated", og)
    mix = lin(pre + ".self_attn.o_proj", og)

save("mix", mix)
h1 = h + mix; save("h_mid", h1)
n2 = mx.fast.rms_norm(h1, t(pre + ".post_attention_layernorm.weight"), EPS); save("ln2", n2)
gp = lin(pre + ".mlp.gate_proj", n2); save("gatep", gp)
up = lin(pre + ".mlp.up_proj", n2); save("upp", up)
sw = nn.silu(gp) * up; save("swiglu", sw)
mlp = lin(pre + ".mlp.down_proj", sw); save("mlp_out", mlp)
h2 = h1 + mlp; save("h_out", h2)
print("wrote", len(os.listdir(out)) // 2, "tensors to", out)
