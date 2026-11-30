"""Golden for the sparse indexer + sparse decode attention (layer 3, context 3002 > 2048 so selection is active).
  PYTHONPATH=... python3 oracle/dump_indexer_golden.py <model_dir> oracle/golden/indexer
Prefix = positions 0..3000 (3001 tokens, already in the caches); decode token = position 3001 (x_dec).
"""
import json, sys, math
from pathlib import Path
import numpy as np
import mlx.core as mx
from mlx_vlm.models.qwen4_exp import language as L
from mlx_vlm.models.qwen3_5.language import Qwen3_5RotaryEmbedding

def bf(a, path): np.array(a.astype(mx.bfloat16).view(mx.uint16)).tofile(path)
def f32(a, path): np.array(a.astype(mx.float32)).tofile(path)
def i32(a, path): np.array(a.astype(mx.int32)).tofile(path)

def main():
    model_dir, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    cfg = json.load(open(model_dir / "config.json")); q = cfg["quantization"]; tc = cfg["text_config"]
    default = dict(group_size=q["group_size"], bits=q["bits"])
    idx = json.load(open(model_dir / "model.safetensors.index.json"))["weight_map"]
    nh, nkv, hd = tc["num_attention_heads"], tc["num_key_value_heads"], tc["head_dim"]
    eps = tc["rms_norm_eps"]; rp = tc["rope_parameters"]
    rot = Qwen3_5RotaryEmbedding(int(hd * rp["partial_rotary_factor"]), max_position_embeddings=tc["max_position_embeddings"], base=rp["rope_theta"], mrope_section=rp["mrope_section"], rope_parameters=rp)
    layer = 3; pre = f"language_model.model.layers.{layer}.self_attn"
    def lin(name):
        full = f"{pre}.{name}"; o = q.get(full, default)
        sh = mx.load(str(model_dir / idx[full + ".weight"])); return sh[full + ".weight"], sh[full + ".scales"], sh[full + ".biases"], o["bits"], o["group_size"]
    def get(name):
        sh = mx.load(str(model_dir / idx[f"{pre}.{name}"])); return sh[f"{pre}.{name}"]
    qm = lambda x, t: mx.quantized_matmul(x, t[0], t[1], t[2], transpose=True, group_size=t[4], bits=t[3])
    qp, kp, vp, op, ip = (lin(n) for n in ("q_proj", "k_proj", "v_proj", "o_proj", "indexer.index_qk_proj"))
    qn, kn = L.Qwen4ExpRMSNorm(hd, eps=eps), L.Qwen4ExpRMSNorm(hd, eps=eps); qn.weight, kn.weight = get("q_norm.weight"), get("k_norm.weight")
    iq, ik = L.Qwen4ExpRMSNorm(128, eps=eps), L.Qwen4ExpRMSNorm(128, eps=eps); iq.weight, ik.weight = get("indexer.q_layernorm.weight"), get("indexer.k_layernorm.weight")
    N = 3002  # total tokens including the decode token
    mx.random.seed(2024)
    x = (mx.random.normal((1, N, 2560)) * 1.0).astype(mx.bfloat16)
    # ---- K/V caches for all tokens (reference projections)
    ko, vo = qm(x, kp), qm(x, vp)
    keys = kn(ko.reshape(1, N, nkv, -1)).transpose(0, 2, 1, 3); values = vo.reshape(1, N, nkv, -1).transpose(0, 2, 1, 3)
    pos = mx.tile(mx.expand_dims(mx.arange(N), 0), (3, 1, 1))
    # decode token query
    qo = qm(x[:, -1:], qp)
    queries, gate = mx.split(qo.reshape(1, 1, nh, -1), 2, axis=-1); gate = gate.reshape(1, 1, -1)
    queries = qn(queries).transpose(0, 2, 1, 3)
    q_last, keys = rot.apply_rotary(queries, keys, pos[:, :, :] if False else pos, unsqueeze_dim=1) if False else (None, None)
    # apply rope separately: queries at position N-1, keys at positions 0..N-1
    qr, _ = rot.apply_rotary(queries, queries, mx.full((3, 1, 1), N - 1), unsqueeze_dim=1)
    keys = kn(ko.reshape(1, N, nkv, -1)).transpose(0, 2, 1, 3)
    _, kr = rot.apply_rotary(keys, keys, pos, unsqueeze_dim=1)
    # ---- indexer
    qk = qm(x, ip).reshape(1, N, 5, 128)
    raw = qk[:, :, 4]                                   # [1,N,128]
    qi = iq(qk[:, -1:, :4]).transpose(0, 2, 1, 3)       # [1,4,1,128]
    qi, _ = rot.apply_rotary(qi, qi, mx.full((3, 1, 1), N - 1), unsqueeze_dim=1)
    nb = N // 4
    pooled = ik(mx.mean(raw[:, :nb * 4].reshape(1, nb, 4, 128).astype(mx.float32), axis=2).astype(raw.dtype))   # [1,nb,128]
    pooled = pooled[:, None]                            # [1,1,nb,128]
    bpos = mx.tile(mx.expand_dims(mx.arange(nb) * 4, 0), (3, 1, 1)) if False else mx.expand_dims(mx.arange(nb) * 4, 0)
    pooled_r, _ = rot.apply_rotary(pooled, pooled, mx.tile(bpos[None], (3, 1, 1)), unsqueeze_dim=1)
    scores = qi.astype(mx.float32) @ pooled_r.astype(mx.float32).transpose(0, 1, 3, 2)   # [1,4,1,nb]
    scores = mx.sum(mx.maximum(scores, 0), axis=1) / math.sqrt(128)                       # [1,1,nb]
    sel = mx.argpartition(scores, kth=-512, axis=-1)[..., -512:]
    sel = mx.sort(sel, axis=-1)
    tok_mask = mx.zeros((N,), dtype=mx.bool_)
    sel_np = np.array(sel).reshape(-1)
    m = np.zeros(N, dtype=bool)
    for b in sel_np: m[b * 4:b * 4 + 4] = True
    m[nb * 4:N] = True                                   # tail (incomplete block) incl. the decode token itself
    mask = mx.array(m)[None, None, None, :]
    attn = mx.fast.scaled_dot_product_attention(qr, kr, values, scale=hd ** -0.5, mask=mask)
    attn = attn.transpose(0, 2, 1, 3).reshape(1, 1, -1)
    gated = attn * mx.sigmoid(gate); res = qm(gated, op)
    mx.eval(res, scores, sel, pooled_r, qi, qr, kr)
    # ---- dump
    bf(x[0, -1], out / "x_dec.bin")
    bf(kr[0, :, :N - 1], out / "kcache.bin"); bf(values[0, :, :N - 1], out / "vcache.bin")   # [2][3001][256] (positions 0..3000)
    bf(raw[0, :N - 1], out / "raw_keys.bin")                                                   # [3001,128] (indexer raw keys, prefix)
    bf(pooled_r[0, 0], out / "pooled.bin")                                                      # [750,128] roped pooled keys
    bf(qi[0, :, 0], out / "q_idx.bin"); f32(scores[0, 0], out / "scores.bin"); i32(sel[0, 0], out / "selected.bin")
    bf(attn[0, 0], out / "attn.bin"); bf(gated[0, 0], out / "gated.bin"); bf(res[0, 0], out / "out.bin")
    bf(qr[0, :, 0], out / "q_rope.bin")
    # the decode token's own K/V (position N-1) so the Rust prep can be checked
    bf(kr[0, :, N - 1], out / "k_dec.bin"); bf(values[0, :, N - 1], out / "v_dec.bin")
    json.dump(dict(N=N, nb=nb, layer=layer, k_ties=bool((np.array(scores).reshape(-1) == np.sort(np.array(scores).reshape(-1))[-512]).sum() > 1)), open(out / "meta.json", "w"))
    print("done", N, nb)
main()
