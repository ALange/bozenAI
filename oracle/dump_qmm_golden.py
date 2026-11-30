"""Golden vectors for the quantized matmul kernel, straight from real checkpoint tensors.
  B=/Applications/oMLX.app/Contents/Resources/Python
  PYTHONPATH=$B/framework-mlx-base/lib/python3.11/site-packages $B/cpython-3.11/bin/python3 oracle/dump_qmm_golden.py <model_dir> oracle/golden/qmm
Writes per case: <case>.x.bin (bf16 [M,K]), <case>.y.bin (bf16 [M,N]) and cases.json.
"""
import json, sys
from pathlib import Path
import numpy as np
import mlx.core as mx

NAMES = [
    "language_model.model.layers.0.linear_attn.in_proj_qkv",
    "language_model.model.layers.0.linear_attn.in_proj_a",
    "language_model.model.layers.0.linear_attn.out_proj",
    "language_model.model.layers.0.mlp.shared_expert_gate",
    "language_model.model.layers.0.mlp.shared_expert.down_proj",
    "language_model.model.layers.0.attn_hyper_connection.input_mix_weight_down",
    "language_model.model.layers.0.attn_hyper_connection.input_mix_weight_up",
    "language_model.model.layers.0.attn_hyper_connection.block_inject_weight",
    "language_model.lm_head",
]

def to_bin(a: mx.array, path):
    # bf16 raw bytes: view as uint16
    u = np.array(a.astype(mx.bfloat16).view(mx.uint16))
    u.tofile(path)

def main():
    model_dir, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    cfg = json.load(open(model_dir / "config.json"))
    q = cfg["quantization"]
    default = dict(group_size=q["group_size"], bits=q["bits"])
    idx = json.load(open(model_dir / "model.safetensors.index.json"))["weight_map"]
    mx.random.seed(0)
    cases = []
    for name in NAMES:
        o = q.get(name, default)
        bits, gs = o["bits"], o["group_size"]
        shard = mx.load(str(model_dir / idx[name + ".weight"]))
        w, s, b = (shard[name + suf] for suf in (".weight", ".scales", ".biases"))
        N = w.shape[0]; K = s.shape[1] * gs
        for M in (1, 5):
            x = (mx.random.normal((M, K)) * 0.5).astype(mx.bfloat16)
            y = mx.quantized_matmul(x, w, s, b, transpose=True, group_size=gs, bits=bits)
            mx.eval(y)
            case = f"{name.split('model.')[-1] if 'layers' in name else name}.M{M}".replace(".", "_")
            to_bin(x, out / f"{case}.x.bin"); to_bin(y, out / f"{case}.y.bin")
            cases.append(dict(case=case, tensor=name, M=M, N=N, K=K, bits=bits, group_size=gs))
            print(case, M, N, K, bits, gs, flush=True)
    json.dump(cases, open(out / "cases.json", "w"), indent=1)

if __name__ == "__main__":
    main()
