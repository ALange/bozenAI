"""Reference bytes for crates/weights/src/fp_quant.rs (nvfp4 / mxfp8 expert weights).

Decodes real Inkling-2-Mini expert tensors with MLX (the engine's numeric oracle) into
crates/weights/tests/data/inkling_fp.bin:

    "IFP1"
    nvfp4: rows u32, k u32, global_scale f32, codes u32[rows*k/8], scales u8[rows*k/16], ref f32[rows*k]
    mxfp8: rows u32, k u32,              codes u32[rows*k/4], scales u8[rows*k/32], ref f32[rows*k]

Run with oMLX's bundled MLX:
    PYTHONPATH=/Applications/oMLX.app/Contents/Resources/Python/framework-mlx-base/lib/python3.11/site-packages \
    /Applications/oMLX.app/Contents/Resources/Python/cpython-3.11/bin/python3 oracle/inkling_fp_ref.py <model_dir>
"""
import json
import struct
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

ROWS = 4
SHARDS = ["model-00001-of-00004.safetensors", "model-00002-of-00004.safetensors",
          "model-00003-of-00004.safetensors", "model-00004-of-00004.safetensors"]


def read(model: Path, names: set[str]) -> dict:
    out = {}
    for shard in SHARDS:
        with open(model / shard, "rb") as fh:
            hlen = struct.unpack("<Q", fh.read(8))[0]
            hdr = json.loads(fh.read(hlen))
            base = 8 + hlen
            for name, ent in hdr.items():
                if name in names:
                    b, e = ent["data_offsets"]
                    fh.seek(base + b)
                    out[name] = fh.read(e - b)
    return out


def section(weight: bytes, scales: bytes, rows: int, k: int, bits: int,
            group: int, global_scale: bytes | None, mode: str) -> bytes:
    w = mx.array(weight, dtype=mx.uint8).view(mx.uint32).reshape(1, rows, k * bits // 32)
    s = mx.array(scales, dtype=mx.uint8).reshape(1, rows, k // group)
    gs = None if global_scale is None else mx.array(global_scale, dtype=mx.uint8).view(mx.float32)[0]
    ref = mx.dequantize(w[0], s[0], None, group_size=group, bits=bits, mode=mode,
                        global_scale=gs, dtype=mx.float32)
    mx.eval(ref)
    head = struct.pack("<II", rows, k) + (struct.pack("<f", float(np.array(gs).item())) if gs is not None else b"")
    return head + weight + scales + np.array(ref, dtype=np.float32).tobytes()


def main() -> None:
    model = Path(sys.argv[1] if len(sys.argv) > 1 else
                 "~/.omlx/models/junafinity/Inkling-2-Mini-Uncensored-MLX-oQ8").expanduser()
    nv, mx8 = "model.layers.0.mlp.experts.w13", "model.layers.20.mlp.experts.w13"
    t = read(model, {f"{nv}.{s}" for s in ("weight", "scales", "global_scale")}
             | {f"{mx8}.{s}" for s in ("weight", "scales")})
    k, rows = 2304, ROWS
    nv_weight = t[f"{nv}.weight"][: rows * k // 8 * 4]          # first `rows` experts-rows
    nv_scales = t[f"{nv}.scales"][: rows * k // 16]
    mx_weight = t[f"{mx8}.weight"][: rows * k // 4 * 4]
    mx_scales = t[f"{mx8}.scales"][: rows * k // 32]
    blob = (b"IFP1"
            + section(nv_weight, nv_scales, rows, k, 4, 16, t[f"{nv}.global_scale"], "nvfp4")
            + section(mx_weight, mx_scales, rows, k, 8, 32, None, "mxfp8"))
    out = Path(__file__).resolve().parent.parent / "crates/weights/tests/data/inkling_fp.bin"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(blob)
    print(f"wrote {out} ({len(blob)} bytes)")


if __name__ == "__main__":
    main()
