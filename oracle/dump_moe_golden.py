"""Golden vectors for the MoE block (Qwen4ExpSparseMoeBlock) with real weights, built from the reference's own ops.
  PYTHONPATH=... python3 oracle/dump_moe_golden.py <model_dir> oracle/golden/moe
"""
import json, sys
from pathlib import Path
import numpy as np
import mlx.core as mx
import mlx.nn as nn

def to_bin(a, path, dt=None):
    if a.dtype == mx.int32 or a.dtype == mx.uint32:
        np.array(a.astype(mx.int32)).tofile(path)
    else:
        np.array(a.astype(mx.bfloat16).view(mx.uint16)).tofile(path)

def main():
    model_dir, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    cfg = json.load(open(model_dir / "config.json")); q = cfg["quantization"]
    default = dict(group_size=q["group_size"], bits=q["bits"])
    idx = json.load(open(model_dir / "model.safetensors.index.json"))["weight_map"]
    top_k = cfg["text_config"]["num_experts_per_tok"]
    cases = []
    for layer in (0, 7, 40):
        pre = f"language_model.model.layers.{layer}.mlp"
        cache = {}
        def lin(name):
            full = f"{pre}.{name}"; o = q.get(full, default)
            if idx[full + ".weight"] not in cache:
                cache[idx[full + ".weight"]] = mx.load(str(model_dir / idx[full + ".weight"]))
            sh = cache[idx[full + ".weight"]]
            return sh[full + ".weight"], sh[full + ".scales"], sh[full + ".biases"], o["bits"], o["group_size"]
        gname = f"{pre}.gate.weight"
        gate_w = mx.load(str(model_dir / idx[gname]))[gname]
        sw = {n: lin(f"switch_mlp.{n}") for n in ("gate_proj", "up_proj", "down_proj")}
        sh = {n: lin(f"shared_expert.{n}") for n in ("gate_proj", "up_proj", "down_proj")}
        sg = lin("shared_expert_gate")
        qm = lambda x, t: mx.quantized_matmul(x, t[0], t[1], t[2], transpose=True, group_size=t[4], bits=t[3])
        def gqm(x, t, inds):
            return mx.gather_qmm(x, t[0], t[1], t[2], rhs_indices=inds, transpose=True, group_size=t[4], bits=t[3])
        for M in (1, 6):
            mx.random.seed(100 + M + layer)
            x = (mx.random.normal((M, 2560)) * 1.0).astype(mx.bfloat16)
            logits = x @ gate_w.T
            probs = mx.softmax(logits, axis=-1, precise=True)
            inds = mx.argpartition(probs, kth=-top_k, axis=-1)[..., -top_k:]
            scores = mx.take_along_axis(probs, inds, axis=-1)
            scores = scores / scores.sum(axis=-1, keepdims=True)
            xe = mx.expand_dims(x, (-2, -3))
            up = gqm(xe, sw["up_proj"], inds); gate = gqm(xe, sw["gate_proj"], inds)
            act = nn.silu(gate) * up
            down = gqm(act, sw["down_proj"], inds).squeeze(-2)          # [M, top_k, 2560]
            y = (down * scores[..., None]).sum(axis=-2)
            shared = qm(nn.silu(qm(x, sh["gate_proj"])) * qm(x, sh["up_proj"]), sh["down_proj"])
            sgate = qm(x, sg)
            shared = mx.sigmoid(sgate) * shared
            o = y + shared
            mx.eval(x, logits, inds, scores, act, down, y, shared, sgate, o)
            case = f"layer{layer}.M{M}"
            # canonicalize slot order: sort slots by expert index so the Rust side can compare directly
            order = mx.argsort(inds, axis=-1)
            inds_s = mx.take_along_axis(inds, order, axis=-1)
            scores_s = mx.take_along_axis(scores, order, axis=-1)
            for k, v in dict(x=x, logits=logits, inds=inds_s, scores=scores_s, shared=shared, sgate=sgate, out=o, y=y).items():
                to_bin(v, out / f"{case}.{k}.bin")
            cases.append(dict(case=case, layer=layer, prefix=pre, M=M, top_k=top_k))
            print(case, flush=True)
    json.dump(cases, open(out / "cases.json", "w"), indent=1)
main()
