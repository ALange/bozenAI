"""Dump reference tensors from MLX (mlx-vlm qwen4_exp) for parity-testing the Rust engine.

Run with oMLX's bundled Python (needs ~140 GB RAM: quit oMLX first):
  B=/Applications/oMLX.app/Contents/Resources/Python
  PYTHONPATH=$B/framework-mlx-base/lib/python3.11/site-packages $B/cpython-3.11/bin/python3 oracle/dump_reference.py <model_dir> oracle/out [--steps 64]

Per prompt it writes oracle/out/<name>/:
  meta.json          prompt text, token ids, greedy continuation ids/text
  layer_XX.npy       float32 decoder-layer outputs, [T, 4*hidden] (hyper-connection streams)
  final_hidden.npy   float32 after the final 4->1 mixer, [T, hidden]
  logits_last.npy    float32 [vocab] logits at the last prompt position
"""
import json, sys, time
from pathlib import Path
import numpy as np
import mlx.core as mx

PROMPTS = {
    "haiku": "Write a haiku about Krakow.",
    "math": "What is 17 * 23? Answer with just the number.",
    "short": "Hi",
}

def main():
    model_dir, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
    steps = int(sys.argv[sys.argv.index("--steps") + 1]) if "--steps" in sys.argv else 64
    from mlx_vlm import load
    from mlx_vlm.models.qwen4_exp import language as L
    t0 = time.time()
    model, processor = load(str(model_dir))
    tok = getattr(processor, "tokenizer", processor)
    lm = model.language_model
    print(f"loaded in {time.time()-t0:.1f}s", flush=True)

    # Record every decoder layer's output.
    captured = []
    orig = L.Qwen4ExpDecoderLayer.__call__
    def hooked(self, *a, **k):
        out = orig(self, *a, **k)
        captured.append(out)
        return out
    L.Qwen4ExpDecoderLayer.__call__ = hooked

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
        mx.eval(last, *captured)
        for i, h in enumerate(captured):
            np.save(d / f"layer_{i:02d}.npy", np.array(h[0].astype(mx.float32)))
        np.save(d / "logits_last.npy", np.array(last))

        gen = []
        nxt = int(mx.argmax(last).item())
        captured.clear()
        for _ in range(steps):
            gen.append(nxt)
            if nxt in (tok.eos_token_id,):
                break
            r = lm(mx.array([[nxt]]), cache=cache)
            lg = getattr(r, "logits", r)
            nxt = int(mx.argmax(lg[0, -1]).item())
            captured.clear()
        json.dump({"name": name, "text": text, "prompt": prompt, "ids": ids,
                   "greedy_ids": gen, "greedy_text": tok.decode(gen)},
                  open(d / "meta.json", "w"), indent=1, ensure_ascii=False)
        print(name, len(ids), "tokens ->", repr(tok.decode(gen[:30])), flush=True)

if __name__ == "__main__":
    main()
