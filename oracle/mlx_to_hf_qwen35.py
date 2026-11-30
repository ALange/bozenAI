"""Turn an MLX-quantized Qwen3.8-27B (qwen3_5) checkpoint back into an HF-format bf16 checkpoint that llama.cpp's
convert_hf_to_gguf.py accepts, so test GGUFs can be made from the same weights BozenAI runs natively.

Undoes MLX's sanitize step and the quantization:
  - quantized tensors (U32 + .scales/.biases, affine `scale * q + bias`) -> bf16
  - norm weights were stored as (1 + w): subtract 1 again (every `*norm.weight` except `linear_attn.norm`, which MLX
    and llama.cpp both leave unshifted)
  - conv1d [C, K, 1] -> HF [C, 1, K]
  - config.json without the quantization sections; tokenizer / template files copied
Tensor names stay as they are (llama.cpp strips the `language_model.` prefix itself).

Usage: python3 oracle/mlx_to_hf_qwen35.py <mlx_model_dir> <out_dir>
"""
import sys, os, json, glob, struct, shutil
import numpy as np
import torch
from safetensors.torch import save_file

src, dst = sys.argv[1], sys.argv[2]
os.makedirs(dst, exist_ok=True)
cfg = json.load(open(os.path.join(src, "config.json")))
q = cfg.get("quantization") or cfg.get("quantization_config") or {}
bits_default, gs_default = q.get("bits", 4), q.get("group_size", 64)

hdr = {}
for f in sorted(glob.glob(os.path.join(src, "*.safetensors"))):
    with open(f, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        h = json.loads(fh.read(n))
    for k, v in h.items():
        if k != "__metadata__":
            hdr[k] = (f, 8 + n, v)

def raw(k):
    f, base, e = hdr[k]
    s, t = e["data_offsets"]
    with open(f, "rb") as fh:
        fh.seek(base + s)
        return fh.read(t - s), e

def as_f32(k):
    b, e = raw(k)
    dt = e["dtype"]
    if dt == "BF16":
        a = (np.frombuffer(b, np.uint16).astype(np.uint32) << 16).view(np.float32)
    elif dt == "F32":
        a = np.frombuffer(b, np.float32)
    elif dt == "F16":
        a = np.frombuffer(b, np.float16).astype(np.float32)
    else:
        raise SystemExit(f"{k}: unexpected dtype {dt}")
    return a.reshape(e["shape"])

def dequant(prefix):
    wb, we = raw(prefix + ".weight")
    s, b = as_f32(prefix + ".scales"), as_f32(prefix + ".biases")
    ov = q.get(prefix) if isinstance(q.get(prefix), dict) else None
    bits = ov["bits"] if ov else bits_default
    gs = ov["group_size"] if ov else gs_default
    words = np.frombuffer(wb, np.uint32).reshape(we["shape"])
    n, kw = words.shape
    k = kw * 32 // bits
    bitstream = np.unpackbits(words.view(np.uint8).reshape(n, -1), axis=1, bitorder="little")
    codes = bitstream.reshape(n, k, bits).astype(np.uint32)
    codes = (codes * (1 << np.arange(bits, dtype=np.uint32))).sum(axis=2).astype(np.float32)
    w = codes.reshape(n, k // gs, gs) * s[:, :, None] + b[:, :, None]
    return w.reshape(n, k)

out, size, shard = {}, 0, 0
index = {}
def flush(final=False):
    global out, size, shard
    if not out:
        return
    shard += 1
    name = f"model-{shard:05d}.safetensors"
    save_file(out, os.path.join(dst, name), metadata={"format": "pt"})
    for k in out:
        index[k] = name
    print(f"wrote {name} ({size / 1e9:.1f} GB)", flush=True)
    out, size = {}, 0

done = set()
for k in sorted(hdr):
    if k in done or k.endswith(".scales") or k.endswith(".biases"):
        continue
    e = hdr[k][2]
    if e["dtype"] == "U32":
        prefix = k[: -len(".weight")]
        w = dequant(prefix)
    else:
        w = as_f32(k)
        # every norm weight (incl. mtp.pre_fc_norm_{embedding,hidden}) except linear_attn.norm
        if "norm" in k.rsplit(".", 2)[-2] and k.endswith(".weight") and w.ndim == 1 and "linear_attn.norm" not in k:
            w = w - 1.0
        if "conv1d.weight" in k and w.ndim == 3 and w.shape[-1] == 1:
            w = np.moveaxis(w, 2, 1)        # [C, K, 1] -> [C, 1, K]
    t = torch.from_numpy(np.ascontiguousarray(w, dtype=np.float32)).to(torch.bfloat16)
    # A_log stays in float32 like the HF release (MLX keeps it uncast too)
    if k.endswith("A_log"):
        t = t.to(torch.float32)
    out[k] = t
    size += t.numel() * t.element_size()
    done.add(k)
    if size > 5e9:
        flush()
flush(final=True)
json.dump({"metadata": {}, "weight_map": index}, open(os.path.join(dst, "model.safetensors.index.json"), "w"))

for key in ("quantization", "quantization_config"):
    cfg.pop(key, None)
json.dump(cfg, open(os.path.join(dst, "config.json"), "w"), indent=2)
for f in os.listdir(src):
    if f.endswith((".json", ".jinja", ".txt", ".model")) and f not in ("config.json", "model.safetensors.index.json"):
        shutil.copy(os.path.join(src, f), os.path.join(dst, f))
print("done:", len(done), "tensors")
