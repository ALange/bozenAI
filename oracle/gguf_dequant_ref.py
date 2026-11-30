"""Golden data for BozenAI's GGML dequantizers (crates/weights/src/gguf_dequant.rs).

For every GGML block type BozenAI decodes, random valid blocks are decoded with llama.cpp's reference dequantizers
(gguf-py/gguf/quants.py) and written as: per type [u32 type_id][u32 n_values][u32 n_bytes][raw bytes][f32 values].
Usage: python3 oracle/gguf_dequant_ref.py <path/to/llama.cpp> <out.bin>
"""
import sys, os, struct
import numpy as np
sys.path.insert(0, os.path.join(sys.argv[1], "gguf-py"))
from gguf import quants, GGMLQuantizationType as T, GGML_QUANT_SIZES

TYPES = ["F16", "BF16", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K",
         "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ1_S", "IQ1_M", "IQ4_NL", "IQ4_XS", "TQ1_0", "TQ2_0", "MXFP4"]
rng = np.random.default_rng(1234)
out = open(sys.argv[2], "wb")
for name in TYPES:
    qt = getattr(T, name)
    bs, bb = GGML_QUANT_SIZES[qt]
    nblk = 16 if bs > 1 else 512
    blocks = []
    for _ in range(nblk):
        for _try in range(1000):
            raw = rng.integers(0, 256, size=bb, dtype=np.uint8)
            if name == "BF16":   # keep bf16 finite and not NaN
                raw[1] &= 0x7f; raw[1] = min(raw[1], 0x7e)
            y = quants.dequantize(raw, qt)
            if np.all(np.isfinite(y)) and np.max(np.abs(y)) < 1e30:
                blocks.append(raw); break
        else:
            raise SystemExit(f"{name}: no finite block found")
    data = np.concatenate(blocks)
    y = quants.dequantize(data, qt).astype(np.float32).ravel()
    out.write(struct.pack("<III", int(qt), y.size, data.size))
    out.write(data.tobytes()); out.write(y.tobytes())
    print(f"{name:8s} {nblk} blocks, {y.size} values")
out.close()
