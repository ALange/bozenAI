"""Golden vectors for the full-attention layer (Qwen4ExpAttention, dense path) with real weights.
  PYTHONPATH=... python3 oracle/dump_attn_golden.py <model_dir> oracle/golden/attn
call0: T=21 fresh; call1: T=1 continuing with the KV cache (offset 21).
"""
import json, sys
from pathlib import Path
import numpy as np
import mlx.core as mx
import mlx.nn as nn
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
    rot = Qwen3_5RotaryEmbedding(int(hd * rp["partial_rotary_factor"]), max_position_embeddings=tc["max_position_embeddings"],
                                 base=rp["rope_theta"], mrope_section=rp["mrope_section"], rope_parameters=rp)
    cases = []
    for layer in (3, 11, 23):
        pre = f"language_model.model.layers.{layer}.self_attn"
        def lin(name):
            full = f"{pre}.{name}"; o = q.get(full, default)
            sh = mx.load(str(model_dir / idx[full + ".weight"]))
            return sh[full + ".weight"], sh[full + ".scales"], sh[full + ".biases"], o["bits"], o["group_size"]
        def get(name):
            sh = mx.load(str(model_dir / idx[f"{pre}.{name}"])); return sh[f"{pre}.{name}"]
        qm = lambda x, t: mx.quantized_matmul(x, t[0], t[1], t[2], transpose=True, group_size=t[4], bits=t[3])
        qp, kp, vp, op = (lin(n) for n in ("q_proj", "k_proj", "v_proj", "o_proj"))
        qn, kn = L.Qwen4ExpRMSNorm(hd, eps=eps), L.Qwen4ExpRMSNorm(hd, eps=eps)
        qn.weight, kn.weight = get("q_norm.weight"), get("k_norm.weight")
        mx.random.seed(31 + layer)
        keys_c = values_c = None; offset = 0
        for call, T in enumerate((21, 1)):
            x = (mx.random.normal((1, T, 2560)) * 1.0).astype(mx.bfloat16)
            qo, ko, vo = qm(x, qp), qm(x, kp), qm(x, vp)
            queries, gate = mx.split(qo.reshape(1, T, nh, -1), 2, axis=-1)
            gate = gate.reshape(1, T, -1)
            queries = qn(queries).transpose(0, 2, 1, 3)
            keys = kn(ko.reshape(1, T, nkv, -1)).transpose(0, 2, 1, 3)
            values = vo.reshape(1, T, nkv, -1).transpose(0, 2, 1, 3)
            pos = mx.tile(mx.expand_dims(mx.arange(offset, offset + T), 0), (3, 1, 1))
            queries, keys = rot.apply_rotary(queries, keys, pos, unsqueeze_dim=1)
            keys_c = keys if keys_c is None else mx.concatenate([keys_c, keys], axis=2)
            values_c = values if values_c is None else mx.concatenate([values_c, values], axis=2)
            mask = "causal" if T > 1 else None
            attn = mx.fast.scaled_dot_product_attention(queries, keys_c, values_c, scale=hd ** -0.5, mask=mask)
            attn = attn.transpose(0, 2, 1, 3).reshape(1, T, -1)
            gated = attn * mx.sigmoid(gate)
            res = qm(gated, op)
            mx.eval(res, queries, keys, attn, gated)
            case = f"layer{layer}.call{call}"
            # q,k,v as [T, heads, hd]
            for k_, v_ in dict(x=x, qproj=qo, queries=queries.transpose(0, 2, 1, 3), keys=keys.transpose(0, 2, 1, 3), values=values.transpose(0, 2, 1, 3),
                               attn=attn, gated=gated, out=res).items():
                bf(v_[0], out / f"{case}.{k_}.bin")
            offset += T
            cases.append(dict(case=case, layer=layer, prefix=pre, T=T, call=call, pos0=offset - T))
            print(case, flush=True)
    json.dump(cases, open(out / "cases.json", "w"), indent=1)
main()
