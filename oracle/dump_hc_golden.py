"""Golden vectors for the hyper-connection block (Qwen4ExpGatedResidual) using the reference's own compiled ops.
  PYTHONPATH=... python3 oracle/dump_hc_golden.py <model_dir> oracle/golden/hc
"""
import json, sys
from pathlib import Path
import numpy as np
import mlx.core as mx
from mlx_vlm.models.qwen4_exp import language as L

HC, H = 4, 2560

def to_bin(a, path):
    np.array(a.astype(mx.bfloat16).view(mx.uint16)).tofile(path)

def main():
    model_dir, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    cfg = json.load(open(model_dir / "config.json")); q = cfg["quantization"]
    default = dict(group_size=q["group_size"], bits=q["bits"])
    idx = json.load(open(model_dir / "model.safetensors.index.json"))["weight_map"]
    eps = cfg["text_config"]["rms_norm_eps"]
    cases = []
    for label, prefix, combine in [
        ("layer0_attn", "language_model.model.layers.0.attn_hyper_connection", True),
        ("layer5_mlp", "language_model.model.layers.5.mlp_hyper_connection", True),
        ("final_mixer", "language_model.model.hyper_connection_mixer", False),
    ]:
        def lin(name):
            full = f"{prefix}.{name}"; o = q.get(full, default)
            sh = mx.load(str(model_dir / idx[full + ".weight"]))
            return sh[full + ".weight"], sh[full + ".scales"], sh[full + ".biases"], o["bits"], o["group_size"]
        norm_w = mx.load(str(model_dir / idx[prefix + ".hc_norm.weight"]))[prefix + ".hc_norm.weight"]
        down, up = lin("input_mix_weight_down"), lin("input_mix_weight_up")
        inj = lin("block_inject_weight") if combine else None
        qm = lambda x, t: mx.quantized_matmul(x, t[0], t[1], t[2], transpose=True, group_size=t[4], bits=t[3])
        norm = L._qwen4_rms_norm(H, eps)
        activate, mix_streams, injection_gate = L._qwen4_hyper_pointwise(HC, H)
        for M in (1, 5):
            mx.random.seed(M)
            x = (mx.random.normal((M, HC * H)) * 2.0).astype(mx.bfloat16)
            normed = norm(x, norm_w)
            d = qm(normed, down); act = activate(d); upv = qm(act, up)
            mixed = mix_streams(upv, normed)
            tensors = dict(x=x, normed=normed, down=d, act=act, up=upv, mixed=mixed)
            if combine:
                branch = (mx.random.normal((M, H)) * 0.5).astype(mx.bfloat16)
                injw = injection_gate(qm(normed, inj))
                res = L._qwen4_inject(branch, x, injw)
                tensors.update(branch=branch, injw=injw, out=res)
            mx.eval(*tensors.values())
            case = f"{label}.M{M}"
            for k, v in tensors.items():
                to_bin(v, out / f"{case}.{k}.bin")
            cases.append(dict(case=case, prefix=prefix, M=M, combine=combine, eps=eps,
                              down=[down[3], down[4]], up=[up[3], up[4]], inj=[inj[3], inj[4]] if inj else None))
            print(case, flush=True)
    json.dump(cases, open(out / "cases.json", "w"), indent=1)
main()
