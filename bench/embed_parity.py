#!/usr/bin/env python3
"""Send the same embedding requests (text, items, content parts, every modality, options) to a server and save the vectors,
or compare two saved runs:   embed_parity.py <url> <model> [--key K] --save out.json  |  embed_parity.py --compare a.json b.json
Run it against `bozenai serve` and a private oMLX instance (EMBED_SCRIPT=embed_parity.py bench/bench_omlx_embed.sh <model> --save omlx.json)."""
import sys, json, base64, urllib.request, urllib.error, argparse, pathlib, math
ROOT = pathlib.Path(__file__).resolve().parent.parent
def uri(path, mime): return f"data:{mime};base64," + base64.b64encode(open(path, "rb").read()).decode()
IMG = lambda n: uri(ROOT / "bench" / n, "image/png")
WAV = base64.b64encode(open(ROOT / "bench" / "speech_16k.wav", "rb").read()).decode()
CASES = {
  "text":            lambda m: {"input": "The quick brown fox jumps over the lazy dog."},
  "text batch":      lambda m: {"input": ["a cat on a mat", "quarterly revenue grew twelve percent", "日本語のテキスト 😀"]},
  "image (parts)":   lambda m: {"input": [{"type": "image_url", "image_url": {"url": IMG("vision_small.png")}}]},
  "image (items)":   lambda m: {"items": [{"image": IMG("vision_medium.png")}]},
  "text + image":    lambda m: {"items": [{"text": "a photo of an outdoor scene", "image": IMG("vision_small.png")}]},
  "audio (parts)":   lambda m: {"input": [{"type": "input_audio", "input_audio": {"data": WAV, "format": "wav"}}]},
  "audio (items)":   lambda m: {"items": [{"audio": "data:audio/wav;base64," + WAV}]},
  "text + audio":    lambda m: {"items": [{"text": "someone is speaking", "audio": "data:audio/wav;base64," + WAV}]},
  "text+image+audio": lambda m: {"items": [{"text": "describe", "image": IMG("vision_small.png"), "audio": "data:audio/wav;base64," + WAV}]},
  "manual placeholder": lambda m: {"items": [{"text": "before <|image|> after", "image": IMG("vision_small.png")}]},
  "parts: text+image": lambda m: {"input": [{"type": "text", "text": "line one"}, {"type": "text", "text": "line two"}, {"type": "image_url", "image_url": {"url": IMG("vision_medium.png")}}]},
  "dimensions 256":  lambda m: {"input": "truncate me", "dimensions": 256},
  "max_length 6":    lambda m: {"input": "one two three four five six seven eight nine ten", "max_length": 6},
  "items batch":     lambda m: {"items": [{"text": "alpha"}, {"text": "beta"}, {"image": IMG("vision_small.png")}]},
}
ERRORS = {
  "empty input":         lambda m: {"input": []},
  "strings + parts":     lambda m: {"input": ["plain", {"type": "text", "text": "part"}]},
  "two images":          lambda m: {"input": [{"type": "image_url", "image_url": {"url": IMG("vision_small.png")}}, {"type": "image_url", "image_url": {"url": IMG("vision_small.png")}}]},
  "remote image":        lambda m: {"items": [{"image": "http://example.com/a.png"}]},
  "empty item":          lambda m: {"items": [{}]},
  "unknown item field":  lambda m: {"items": [{"text": "x", "foo": 1}]},
  "bad dimensions":      lambda m: {"input": "x", "dimensions": 0},
  "no truncation":       lambda m: {"input": "word " * 40, "max_length": 8, "truncation": False},
}
def post(url, key, body):
    req = urllib.request.Request(url.rstrip("/") + "/embeddings", data=json.dumps(body).encode(), headers={"Content-Type": "application/json", **({"Authorization": "Bearer " + key} if key else {})})
    try: r = urllib.request.urlopen(req, timeout=300); return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        try: return e.code, json.load(e)
        except Exception: return e.code, {}
if "--compare" in sys.argv:
    a, b = (json.load(open(f)) for f in sys.argv[sys.argv.index("--compare") + 1:][:2]); bad = 0
    for k in a:
        if k not in b: continue
        x, y = a[k], b[k]
        if not isinstance(x.get("vecs"), list):
            continue
        if not isinstance(y.get("vecs"), list):
            print(f"skip  {k:<20} (the other server answered {y['status']}: {y.get('msg', '')[:60]})"); continue
        if x["status"] != y["status"] or len(x["vecs"]) != len(y["vecs"]): print(f"DIFF  {k}: status {x['status']} vs {y['status']}, rows {len(x['vecs'])} vs {len(y['vecs'])}"); bad += 1; continue
        cs = [sum(p * q for p, q in zip(u, v)) / (math.sqrt(sum(p * p for p in u)) * math.sqrt(sum(q * q for q in v))) for u, v in zip(x["vecs"], y["vecs"])]
        worst = min(cs) if cs else 1.0; tk = f"tokens {x['tokens']} vs {y['tokens']}"
        ok = worst > 0.995 and x["tokens"] == y["tokens"]; bad += not ok
        print(f"{'ok  ' if ok else 'DIFF'}  {k:<20} cosine {worst:.5f}  {tk}  dims {len(x['vecs'][0]) if x['vecs'] else 0}")
    for k in a:
        if k in b and not isinstance(a[k].get("vecs"), list):
            ok = a[k]["status"] == b[k]["status"]; bad += not ok
            print(f"{'ok  ' if ok else 'DIFF'}  {k:<26} status {a[k]['status']} vs {b[k]['status']}   [{a[k].get('msg','')[:46]}] [{b[k].get('msg','')[:46]}]")
    sys.exit(1 if bad else 0)
ap = argparse.ArgumentParser(); ap.add_argument("url"); ap.add_argument("model"); ap.add_argument("--key"); ap.add_argument("--save", required=True); a = ap.parse_args()
out = {}
for name, mk in CASES.items():
    st, r = post(a.url, a.key, {"model": a.model, **mk(a.model)})
    out[name] = {"status": st, "vecs": [d["embedding"] for d in r["data"]] if st == 200 else None, "tokens": r.get("usage", {}).get("prompt_tokens") if st == 200 else None, "msg": json.dumps(r)[:200] if st != 200 else ""}
    print(f"{name:<20} -> {st}" + ("" if st == 200 else "  " + out[name]["msg"][:100]))
for name, mk in ERRORS.items():
    st, r = post(a.url, a.key, {"model": a.model, **mk(a.model)})
    msg = (r.get("error", {}).get("message") if isinstance(r.get("error"), dict) else r.get("detail")) or json.dumps(r)
    out["ERR " + name] = {"status": 400 if st in (400, 422) else st, "vecs": None, "tokens": None, "msg": str(msg)[:200]}
    print(f"error {name:<20} -> {st}  {str(msg)[:80]}")
json.dump(out, open(a.save, "w"))
