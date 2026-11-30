"""Golden for sparse PREFILL attention (layer 3, N=3002 tokens, indexer active for queries beyond 2051 tokens).
  PYTHONPATH=... python3 oracle/dump_prefill_golden.py <model_dir> oracle/golden/prefill
Writes x [N,2560] and the reference pre-gate attention output attn [N, 6144] (bf16), plus gated/out for the last 64 rows.
"""
import json, sys, math
from pathlib import Path
import numpy as np
import mlx.core as mx
from mlx_vlm.models.qwen4_exp import language as L
from mlx_vlm.models.qwen3_5.language import Qwen3_5RotaryEmbedding

def bf(a, path): np.array(a.astype(mx.bfloat16).view(mx.uint16)).tofile(path)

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
    N = 3002
    mx.random.seed(77)
    x = (mx.random.normal((1, N, 2560)) * 1.0).astype(mx.bfloat16)
    qo, ko, vo = qm(x, qp), qm(x, kp), qm(x, vp)
    queries, gate = mx.split(qo.reshape(1, N, nh, -1), 2, axis=-1); gate = gate.reshape(1, N, -1)
    queries = qn(queries).transpose(0, 2, 1, 3)
    keys = kn(ko.reshape(1, N, nkv, -1)).transpose(0, 2, 1, 3); values = vo.reshape(1, N, nkv, -1).transpose(0, 2, 1, 3)
    pos = mx.tile(mx.expand_dims(mx.arange(N), 0), (3, 1, 1))
    queries, keys = rot.apply_rotary(queries, keys, pos, unsqueeze_dim=1)
    qk = qm(x, ip).reshape(1, N, 5, 128)
    raw = qk[:, :, 4]
    qi = iq(qk[:, :, :4]).transpose(0, 2, 1, 3)                      # [1,4,N,128]
    qi, _ = rot.apply_rotary(qi, qi, pos, unsqueeze_dim=1)
    nb = N // 4
    pooled = ik(mx.mean(raw[:, :nb * 4].reshape(1, nb, 4, 128).astype(mx.float32), axis=2).astype(raw.dtype))[:, None]
    bpos = mx.tile(mx.expand_dims(mx.arange(nb) * 4, 0)[None], (3, 1, 1))
    pooled_r, _ = rot.apply_rotary(pooled, pooled, bpos, unsqueeze_dim=1)
    scores = qi.astype(mx.float32) @ pooled_r.astype(mx.float32).transpose(0, 1, 3, 2)      # [1,4,N,nb]
    scores = mx.sum(mx.maximum(scores, 0), axis=1) / math.sqrt(128)                          # [1,N,nb]
    query_ends = mx.arange(N) + 1
    complete = query_ends // 4
    valid = mx.arange(nb)[None, None] < complete[None, :, None]
    scores = mx.where(valid, scores, -mx.inf)
    sel = mx.argpartition(scores, kth=-512, axis=-1)[..., -512:]
    mx.eval(sel, complete, scores)
    sel_np = np.array(sel)[0]; comp_np = np.array(complete)
    mask = np.zeros((N, N), dtype=bool)
    for r in range(N):
        e = r + 1
        if comp_np[r] > 512:
            for b in sel_np[r]:
                if b < comp_np[r]: mask[r, b * 4:b * 4 + 4] = True
            mask[r, comp_np[r] * 4:e] = True
        else:
            mask[r, :e] = True
    attn = mx.fast.scaled_dot_product_attention(queries, keys, values, scale=hd ** -0.5, mask=mx.array(mask)[None, None])
    attn = attn.transpose(0, 2, 1, 3).reshape(1, N, -1)
    mx.eval(attn)
    bf(x[0], out / "x.bin"); bf(attn[0], out / "attn.bin")
    np.save(out / "sel_rows.npy", np.sort(sel_np[[2100, 2500, 3001]], axis=-1))
    json.dump(dict(N=N, nb=nb), open(out / "meta.json", "w"))
    print("done", N, "sparse rows:", int((comp_np > 512).sum()))
main()
