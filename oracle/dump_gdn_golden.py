"""Golden vectors for the gated-delta-net layer (Qwen4ExpGatedDeltaNet) with real weights, using the reference's own ops.
  PYTHONPATH=... python3 oracle/dump_gdn_golden.py <model_dir> oracle/golden/gdn
Per layer & scenario writes bf16 .bin (x, mixed, z, a, b, conv_out(post silu), qn, kn, v, g(f32), beta, y, normed, out)
and f32 states, for call 1 (fresh) and call 2 (continuation with carried conv + recurrent state).
"""
import json, sys
from pathlib import Path
import numpy as np
import mlx.core as mx
import mlx.nn as nn
from mlx_vlm.models.qwen4_exp import language as L
from mlx_lm.models.gated_delta import gated_delta_update

def bf(a, path): np.array(a.astype(mx.bfloat16).view(mx.uint16)).tofile(path)
def f32(a, path): np.array(a.astype(mx.float32)).tofile(path)

def main():
    model_dir, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    cfg = json.load(open(model_dir / "config.json")); q = cfg["quantization"]; tc = cfg["text_config"]
    default = dict(group_size=q["group_size"], bits=q["bits"])
    idx = json.load(open(model_dir / "model.safetensors.index.json"))["weight_map"]
    Hk, Hv, Dk, Dv = tc["linear_num_key_heads"], tc["linear_num_value_heads"], tc["linear_key_head_dim"], tc["linear_value_head_dim"]
    key_dim, conv_dim = Hk * Dk, Hk * Dk * 2 + Hv * Dv
    eps = tc["rms_norm_eps"]
    cases = []
    for layer in (0, 1, 22):
        pre = f"language_model.model.layers.{layer}.linear_attn"
        def get(name):
            sh = mx.load(str(model_dir / idx[f"{pre}.{name}"])); return sh[f"{pre}.{name}"]
        def lin(name):
            full = f"{pre}.{name}"; o = q.get(full, default)
            sh = mx.load(str(model_dir / idx[full + ".weight"]))
            return sh[full + ".weight"], sh[full + ".scales"], sh[full + ".biases"], o["bits"], o["group_size"]
        qm = lambda x, t: mx.quantized_matmul(x, t[0], t[1], t[2], transpose=True, group_size=t[4], bits=t[3])
        qkv_w, z_w, b_w, a_w, o_w = (lin(n) for n in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj"))
        conv_w = get("conv1d.weight"); A_log = get("A_log"); dt_bias = get("dt_bias"); norm_w = get("norm.weight")
        norm = L.Qwen4ExpRMSNormGated(Dv, eps=eps, activation="sigmoid"); norm.weight = norm_w
        conv_state = mx.zeros((1, 3, conv_dim), dtype=mx.bfloat16)
        rec_state = mx.zeros((1, Hv, Dv, Dk), dtype=mx.float32)
        mx.random.seed(7 + layer)
        for call, T in enumerate((21, 1)):
            x = (mx.random.normal((1, T, 2560)) * 1.0).astype(mx.bfloat16)
            mixed = qm(x, qkv_w); z = qm(x, z_w); b = qm(x, b_w); a = qm(x, a_w)
            conv_in = mx.concatenate([conv_state, mixed], axis=1)
            conv_out = nn.silu(mx.conv1d(conv_in, conv_w, groups=conv_dim))
            qq, kk, vv = [t.reshape(1, T, h, d) for t, h, d in zip(mx.split(conv_out, [key_dim, 2 * key_dim], -1), [Hk, Hk, Hv], [Dk, Dk, Dv])]
            qn, kn = L.Qwen4ExpGatedDeltaNet._normalize_qk(None, qq, kk)
            y, new_state = gated_delta_update(qn, kn, vv, a, b, A_log, dt_bias, state=rec_state)
            normed = norm(y, z.reshape(1, T, Hv, Dv))
            res = qm(normed.reshape(1, T, -1), o_w)
            g = mx.exp(-mx.exp(A_log.astype(mx.float32)) * nn.softplus(a + dt_bias))
            beta = mx.sigmoid(b)
            new_conv = conv_in[:, -3:, :]
            mx.eval(res, new_state, new_conv, g, beta, y, normed, qn, kn, conv_out)
            case = f"layer{layer}.call{call}"
            for k, v in dict(x=x, mixed=mixed, z=z, a=a, b=b, conv_out=conv_out, qn=qn, kn=kn, y=y, normed=normed, out=res, beta=beta, conv_state_out=new_conv).items():
                bf(v[0], out / f"{case}.{k}.bin")
            f32(g[0], out / f"{case}.g.bin"); f32(new_state[0], out / f"{case}.state_out.bin")
            conv_state, rec_state = new_conv, new_state
            cases.append(dict(case=case, layer=layer, prefix=pre, T=T, call=call))
            print(case, T, flush=True)
    json.dump(cases, open(out / "cases.json", "w"), indent=1)
main()
