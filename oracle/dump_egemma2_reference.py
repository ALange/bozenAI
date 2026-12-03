"""Reference activations of embeddinggemma-2 (mlx_vlm, the implementation oMLX serves) for bozen's checks.
Run with oMLX's bundled Python:  PYTHONPATH=<oMLX site-packages> <python> oracle/dump_egemma2_reference.py <model dir> <out dir>
Writes text.npz: ids / mask / per-layer hidden states / pooled+normalised embeddings for a few prompts."""
import sys, json, numpy as np
import mlx.core as mx
from pathlib import Path
from mlx_vlm.utils import load_model, load_processor
mdir, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
model = load_model(mdir)
proc = load_processor(mdir)
tok = getattr(proc, "tokenizer", proc)
texts = ["hello world", "The quick brown fox jumps over the lazy dog.",
         "Embeddings map text, images and audio into one vector space. " * 20,
         "x " * 700]
cases = ["hello world", "", " leading and  double  spaces ", "Zażółć gęślą jaźń — 日本語のテキスト 😀🚀", "line1\nline2\n\n\n\ttab",
         "<bos>literal<eos> and <|image|> inside <|audio|>", "x" * 3000, "café naïve ﬁ ½ ①", "ünï̈cödé combining e\u0301", "1234567890 3.14159 foo_bar-baz/qux?x=1&y=2"]
json.dump([{"text": c, "ids": tok([c], truncation=True, max_length=4096)["input_ids"][0]} for c in cases], open(out / "tok_cases.json", "w"))
lm = model.language_model
res = {}
for n, t in enumerate(texts):
    enc = tok([t], return_tensors="np", truncation=True, max_length=2048)
    ids = mx.array(enc["input_ids"]); mask = mx.array(enc["attention_mask"])
    emb = lm.embed_tokens(ids) * mx.array(model.config.text_config.hidden_size ** 0.5, dtype=lm.embed_tokens(ids).dtype)
    res[f"ids{n}"] = enc["input_ids"][0].astype(np.int32)
    res[f"emb{n}"] = np.array(emb.astype(mx.float32))[0]
    # layer by layer (copy of TextModel.__call__)
    L = emb.shape[1]; pos = mx.arange(L)
    full = mask[:, None, None, :].astype(mx.bool_)
    sl = full & (mx.abs(pos[:, None] - pos[None, :]) <= lm.config.sliding_window)
    pli = lm.ple(emb)
    h = emb
    for i, layer in enumerate(lm.layers):
        m = sl if lm.config.layer_types[i] == "sliding_attention" else full
        h = layer(h, m, pos[None], pli[:, :, i])
        if i in (0, 5, 11, 23): res[f"h{n}_{i}"] = np.array(h.astype(mx.float32))[0]
    res[f"pli{n}"] = np.array(pli.astype(mx.float32))[0]
    out_h = lm.embedding_projection(lm.norm(h))
    out_ref = model(ids, attention_mask=mask)
    pooled = np.array(out_ref.text_embeds.astype(mx.float32))[0]
    res[f"proj{n}"] = np.array(out_h.astype(mx.float32))[0]
    res[f"vec{n}"] = pooled
    print(n, L, np.linalg.norm(pooled), pooled[:4])
for k, v in res.items():
    (v.astype(np.int32) if k.startswith("ids") else v.astype(np.float32)).tofile(out / f"{k}.bin")
json.dump(texts, open(out / "texts.json", "w"))
