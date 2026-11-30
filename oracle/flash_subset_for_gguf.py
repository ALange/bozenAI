"""Round-trip test data for the Qwen3.8-Flash-Next (qwen4_exp) GGUF mapping without converting the whole ~150 GB model.

From the local MLX (oQ6e) checkpoint this writes two directories with the first N decoder layers (default 4: three
linear-attention layers incl. the PLE layer 1 and full-attention layer 3) plus the MTP head:
  <out>/hf   HF-format bf16 checkpoint for llama.cpp's convert_hf_to_gguf.py (num_hidden_layers = N)
  <out>/ref  the same tensors in the original MLX format (raw bytes), for `bozenai gguf-diff <out>/ref <converted>`
The PLE n-gram shards (2.5 M rows each) are cut to their first ROWS rows on both sides.

HF format vs this checkpoint: norms are already raw (the Flash kernels apply 1 + w themselves), conv1d [C,K,1] -> [C,1,K],
experts `switch_mlp.{gate,up}_proj` -> fused `mlp.experts.gate_up_proj` [E, 2F, H] and `mlp.experts.down_proj`,
n-gram shards `shards.{i}` -> `shard_{i}`.
Usage: python3 oracle/flash_subset_for_gguf.py <mlx_model_dir> <out_dir> [n_layers] [rows]
"""
import sys, os, json, glob, struct, shutil, re
import numpy as np
import torch
from safetensors.torch import save_file

src, out = sys.argv[1], sys.argv[2]
NL = int(sys.argv[3]) if len(sys.argv) > 3 else 4
ROWS = int(sys.argv[4]) if len(sys.argv) > 4 else 1000
hf_dir, ref_dir = os.path.join(out, "hf"), os.path.join(out, "ref")
os.makedirs(hf_dir, exist_ok=True); os.makedirs(ref_dir, exist_ok=True)
cfg = json.load(open(os.path.join(src, "config.json")))
q = cfg.get("quantization") or cfg.get("quantization_config")

hdr = {}
for f in sorted(glob.glob(os.path.join(src, "*.safetensors"))):
    with open(f, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        h = json.loads(fh.read(n))
    for k, v in h.items():
        if k != "__metadata__":
            hdr[k] = (f, 8 + n, v)

def keep(k):
    if k.startswith("vision_tower") or k.startswith("model.visual"):
        return False
    m = re.match(r"language_model\.model\.layers\.(\d+)\.", k)
    return m is None or int(m.group(1)) < NL

def raw(k, row_limit=None):
    f, base, e = hdr[k]
    s, t = e["data_offsets"]
    shape = list(e["shape"])
    nbytes = t - s
    if row_limit is not None and shape[0] > row_limit:
        nbytes = nbytes // shape[0] * row_limit
        shape[0] = row_limit
    with open(f, "rb") as fh:
        fh.seek(base + s)
        return fh.read(nbytes), e["dtype"], shape

def f32(b, dt, shape):
    if dt == "BF16":
        a = (np.frombuffer(b, np.uint16).astype(np.uint32) << 16).view(np.float32)
    elif dt == "F32":
        a = np.frombuffer(b, np.float32)
    else:
        raise SystemExit(f"dtype {dt}")
    return a.reshape(shape)

def dequant(prefix, row_limit=None):
    wb, _, ws = raw(prefix + ".weight", row_limit)
    s = f32(*raw(prefix + ".scales", row_limit))
    b = f32(*raw(prefix + ".biases", row_limit))
    ov = q.get(prefix) if isinstance(q.get(prefix), dict) else None
    bits = ov["bits"] if ov else q["bits"]
    gs = ov["group_size"] if ov else q["group_size"]
    words = np.frombuffer(wb, np.uint32).reshape(ws)
    lead, kw = ws[:-1], ws[-1]
    rows = int(np.prod(lead))
    k = kw * 32 // bits
    bitstream = np.unpackbits(words.reshape(rows, kw).view(np.uint8), axis=1, bitorder="little")
    codes = bitstream.reshape(rows, k, bits).astype(np.uint32)
    codes = (codes * (1 << np.arange(bits, dtype=np.uint32))).sum(axis=2).astype(np.float32)
    w = codes.reshape(rows, k // gs, gs) * s.reshape(rows, k // gs, 1) + b.reshape(rows, k // gs, 1)
    return w.reshape(lead + [k])

hf, ref = {}, {}
def bf(a):
    # float16, not bfloat16: bf16's 8-bit mantissa moves 6-/8-bit weights by a large part of a quantization step and
    # would hide the original grid the round-trip test checks (f16's 10 bits keep it)
    return torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).to(torch.float16)

pending_gu = {}
for k in sorted(hdr):
    if not keep(k) or k.endswith(".scales") or k.endswith(".biases"):
        continue
    e = hdr[k][2]
    shard = ".ngram_embedding.shards." in k
    limit = ROWS if shard else None
    # reference: raw bytes as stored (U32 / BF16 / I64), shards cut to ROWS rows
    for suf in ([".weight", ".scales", ".biases"] if e["dtype"] == "U32" else [""]):
        name = k[: -len(".weight")] + suf if suf else k
        b, dt, shape = raw(name, limit)
        tdt = {"U32": torch.int32, "BF16": torch.bfloat16, "I64": torch.int64, "F32": torch.float32}[dt]
        if dt == "BF16":
            t = torch.frombuffer(bytearray(b), dtype=torch.int16).view(torch.bfloat16).reshape(shape)
        else:
            t = torch.frombuffer(bytearray(b), dtype=tdt).reshape(shape)
        ref[name] = t
    # HF side
    if e["dtype"] == "U32":
        prefix = k[: -len(".weight")]
        w = dequant(prefix, limit)
    elif e["dtype"] == "I64":
        b, _, shape = raw(k)
        hf[k] = torch.frombuffer(bytearray(b), dtype=torch.int64).reshape(shape)
        continue
    else:
        w = f32(*raw(k))
    name = k
    if ("conv1d.weight" in k) and w.ndim == 3 and w.shape[-1] == 1:
        w = np.moveaxis(w, 2, 1)                                     # [C, K, 1] -> [C, 1, K]
    if ".switch_mlp." in k:
        base = k.split(".switch_mlp.")[0]
        part = k.split(".switch_mlp.")[1].split(".")[0]
        if part == "down_proj":
            hf[f"{base}.experts.down_proj"] = bf(w)
        else:
            pending_gu.setdefault(base, {})[part] = w
            if len(pending_gu[base]) == 2:
                gu = np.concatenate([pending_gu[base]["gate_proj"], pending_gu[base]["up_proj"]], axis=1)
                hf[f"{base}.experts.gate_up_proj"] = bf(gu)
                del pending_gu[base]
        continue
    if shard:
        name = re.sub(r"\.shards\.(\d+)\.weight$", r".shard_\1.weight", k)
    hf[name] = bf(w)
assert not pending_gu, pending_gu

def save(d, tensors):
    items = sorted(tensors.items())
    shard, size, n = {}, 0, 0
    for k, t in items:
        shard[k] = t; size += t.numel() * t.element_size()
        if size > 4e9:
            n += 1; save_file(shard, os.path.join(d, f"model-{n:05d}.safetensors"), metadata={"format": "pt"}); shard, size = {}, 0
    if shard:
        n += 1; save_file(shard, os.path.join(d, f"model-{n:05d}.safetensors"), metadata={"format": "pt"})
    print(f"{d}: {len(tensors)} tensors in {n} files")

save(hf_dir, hf)
save(ref_dir, ref)
tc = cfg["text_config"]
tc["num_hidden_layers"] = NL
tc["layer_types"] = tc["layer_types"][:NL]
hf_cfg = dict(cfg); hf_cfg.pop("quantization", None); hf_cfg.pop("quantization_config", None)
json.dump(hf_cfg, open(os.path.join(hf_dir, "config.json"), "w"), indent=2)
json.dump(cfg, open(os.path.join(ref_dir, "config.json"), "w"), indent=2)
for f in os.listdir(src):
    if f.endswith((".json", ".jinja", ".txt", ".model")) and f not in ("config.json", "model.safetensors.index.json"):
        shutil.copy(os.path.join(src, f), os.path.join(hf_dir, f))
