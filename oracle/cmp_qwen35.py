"""Compare the intermediates written by `bozenai q35-probe` with those of `oracle/probe_qwen35.py`.

  bozenai q35-probe <model> <probe_dir> <out_dir> <layer>
  PYTHONPATH=.../site-packages python3 oracle/cmp_qwen35.py <probe_dir> <out_dir>

Both sides write raw float32; shapes come from the probe's `.shape` files.
"""
import numpy as np
import os
import sys

ref, mine = sys.argv[1], sys.argv[2]


def shape(tag):
    p = f"{ref}/{tag}.shape"
    return [int(x) for x in open(p).read().split(",") if x] if os.path.exists(p) else None


def rd(d, tag):
    s = shape(tag)
    a = np.fromfile(f"{d}/{tag}.f32", dtype=np.float32)
    return a.reshape(s) if s else a


def rel(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.sqrt(((a - b) ** 2).sum() / (b**2).sum()))


for tag in ["ln1", "qkv", "z", "b", "a", "g", "beta", "conv_out", "y", "gnorm", "qproj", "gated",
            "mix", "h_mid", "ln2", "gatep", "upp", "swiglu", "mlp_out", "h_out"]:
    if os.path.exists(f"{ref}/{tag}.f32") and os.path.exists(f"{mine}/{tag}.f32"):
        a, b = rd(mine, tag), rd(ref, tag)
        print(f"{tag:<10} rel={rel(a, b):.3e}  absmax mine={np.abs(a).max():.3g} ref={np.abs(b).max():.3g}")

# our qk_n holds q heads then k heads; the probe splits them
if os.path.exists(f"{mine}/qk_n.f32"):
    a = rd(mine, "qk_n")
    t = a.size // (2 * 16 * 128)
    a = a.reshape(t, 2, 16, 128)
    print(f"{'q_n':<10} rel={rel(a[:, 0], rd(ref, 'q_n')):.3e}")
    print(f"{'k_n':<10} rel={rel(a[:, 1], rd(ref, 'k_n')):.3e}")

# head-major q / k against the probe's [1, heads, t, dim]
if os.path.exists(f"{mine}/q.f32") and os.path.exists(f"{ref}/qrot.f32"):
    qr = shape("qrot")
    print(f"{'qrot':<10} rel={rel(rd(mine, 'q').reshape(qr[2], qr[1], qr[3]), rd(ref, 'qrot')[0].transpose(1, 0, 2)):.3e}")
if os.path.exists(f"{mine}/attn.f32") and os.path.exists(f"{ref}/attn.f32"):
    ar = shape("attn")
    print(f"{'attn':<10} rel={rel(rd(mine, 'attn').reshape(ar[2], ar[1], ar[3]), rd(ref, 'attn')[0].transpose(1, 0, 2)):.3e}")
