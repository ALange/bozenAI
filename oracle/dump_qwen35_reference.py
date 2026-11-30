"""Dump reference tensors from MLX (mlx-vlm qwen3_5 = Qwen3.8-27B) for parity-testing the Rust engine.

Run with oMLX's bundled Python (~17 GB RAM: quit oMLX or it competes for memory):
  B=/Applications/oMLX.app/Contents/Resources/Python
  PYTHONPATH=$B/framework-mlx-base/lib/python3.11/site-packages $B/cpython-3.11/bin/python3 \
      oracle/dump_qwen35_reference.py <model_dir> oracle/golden/qwen35 [--steps 64]

Per prompt it writes <out>/<name>/:
  meta.json          prompt text, token ids, greedy continuation ids/text
  layer_XX.npy       float32 decoder-layer outputs, [T, hidden]
  final_hidden.npy   float32 after the final RMSNorm, [T, hidden]
  logits_last.npy    float32 [vocab] logits at the last prompt position
The reference math is stock mlx-vlm: plain-w RMSNorm, per-layer `x + mixer(ln(x))` then `h + mlp(ln(h))`,
interleaved RoPE on head_dim*0.25 dims, GQA 24/4 with sigmoid(q-gate), GDN 16/48/128 with conv 4.
"""
import json, sys, time
from pathlib import Path
import numpy as np
import mlx.core as mx

PROMPTS = {
    "haiku": "Write a haiku about Krakow.",
    "math": "What is 17 * 23? Answer with just the number.",
    "short": "Hi",
    "code": "Write a Rust function that merges two sorted vectors, with tests. Explain the merge step.",
}

def main():
    model_dir, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
    steps = int(sys.argv[sys.argv.index("--steps") + 1]) if "--steps" in sys.argv else 64
    from mlx_vlm import load
    from mlx_vlm.models.qwen3_5 import language as L
    t0 = time.time()
    model, processor = load(str(model_dir))
    tok = getattr(processor, "tokenizer", processor)
    lm = model.language_model
    print(f"loaded in {time.time()-t0:.1f}s", flush=True)

    # Record every decoder layer's output ([B, T, hidden]).
    captured = []
    orig = L.Qwen3_5DecoderLayer.__call__
    def hooked(self, *a, **k):
        out = orig(self, *a, **k)
        captured.append(out)
        return out
    L.Qwen3_5DecoderLayer.__call__ = hooked

    for name, text in PROMPTS.items():
        d = out_dir / name
        d.mkdir(parents=True, exist_ok=True)
        prompt = tok.apply_chat_template(
            [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)
        ids = tok.encode(prompt)
        x = mx.array([ids])
        cache = lm.make_cache()
        captured.clear()
        res = lm(x, cache=cache)
        logits = getattr(res, "logits", res)
        last = logits[0, -1].astype(mx.float32)
        hidden = lm.model.norm(captured[-1])
        mx.eval(last, hidden, *captured)
        assert len(captured) == lm.model.args.num_hidden_layers, len(captured)
        for i, h in enumerate(captured):
            np.save(d / f"layer_{i:02d}.npy", np.array(h[0].astype(mx.float32)))
        np.save(d / "final_hidden.npy", np.array(hidden[0].astype(mx.float32)))
        np.save(d / "logits_last.npy", np.array(last))

        gen = []
        nxt = int(mx.argmax(last).item())
        for _ in range(steps):
            gen.append(nxt)
            if nxt == tok.eos_token_id:
                break
            r = lm(mx.array([[nxt]]), cache=cache)
            lg = getattr(r, "logits", r)
            nxt = int(mx.argmax(lg[0, -1]).item())
        json.dump({"name": name, "text": text, "prompt": prompt, "ids": ids,
                   "greedy_ids": gen, "greedy_text": tok.decode(gen)},
                  open(d / "meta.json", "w"), indent=1, ensure_ascii=False)
        print(f"{name}: {len(ids)} prompt tokens, {len(gen)} greedy -> {tok.decode(gen[:24])!r}", flush=True)

if __name__ == "__main__":
    main()
