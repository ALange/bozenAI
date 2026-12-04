"""Teacher-forced log-probabilities of a text under MLX (mlx-vlm qwen4_exp implementation) for NLL parity of the Rust engine.

  B=/Applications/oMLX.app/Contents/Resources/Python
  PYTHONPATH=$B/framework-mlx-base/lib/python3.11/site-packages $B/cpython-3.11/bin/python3.11 oracle/dump_nll_reference.py <model_dir> <text_file> <out_dir> [n_tokens]

Writes <out_dir>/ids.json (token ids of the text, n_tokens + 1) and <out_dir>/ref.bin ((f32 logprob of the next token, u32 argmax) per
position; the format `bozenai q4m-ppl --ref` reads). <model_dir> must load in mlx-vlm (for a qwen4_moe checkpoint: a copy of the
directory whose config.json says model_type qwen4_exp, see docs/qwen4-moe.md).
"""
import json, struct, sys
from pathlib import Path
import numpy as np
import mlx.core as mx
from mlx_vlm import load

model_dir, text_file, out_dir = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
n = int(sys.argv[4]) if len(sys.argv) > 4 else 1536
out_dir.mkdir(parents=True, exist_ok=True)
model, processor = load(str(model_dir))
tok = getattr(processor, "tokenizer", processor)
ids = tok.encode(Path(text_file).read_text())
assert len(ids) > n, f"only {len(ids)} tokens"
ids = ids[: n + 1]
json.dump(ids, open(out_dir / "ids.json", "w"))
lm = model.language_model
x = mx.array([ids[:-1]])
res = lm(x, cache=lm.make_cache())
logits = getattr(res, "logits", res)[0].astype(mx.float32)
lse = mx.logsumexp(logits, axis=-1)
tgt = mx.array(ids[1:])
lp = mx.take_along_axis(logits, tgt[:, None], axis=-1)[:, 0] - lse
am = mx.argmax(logits, axis=-1)
mx.eval(lp, am)
lp, am = np.array(lp), np.array(am)
with open(out_dir / "ref.bin", "wb") as f:
    for a, b in zip(lp, am): f.write(struct.pack("<fI", float(a), int(b)))
print(f"{n} positions: mean NLL {-lp.mean():.4f}  ppl {np.exp(-lp.mean()):.3f}")
