#!/usr/bin/env python3
"""End-to-end check of POST /v1/embeddings of a running `bozenai serve` on an EmbeddingGemma 2 model: every modality, base64 output, errors.
usage: test_embed_api.py <base_url> <model id> <image> <wav> <frame1,frame2,...>"""
import sys, json, base64, struct, urllib.request, urllib.error, math
url, model, image, wav, frames = sys.argv[1].rstrip("/"), sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5].split(",")
def uri(path, mime): return f"data:{mime};base64," + base64.b64encode(open(path, "rb").read()).decode()
def post(body, key=None):
    req = urllib.request.Request(url + "/embeddings", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try: r = urllib.request.urlopen(req, timeout=120); return r.status, json.load(r)
    except urllib.error.HTTPError as e: return e.code, json.load(e)
def cos(a, b): return sum(x * y for x, y in zip(a, b))
ok = True
def check(name, cond, extra=""):
    global ok; ok &= bool(cond); print(("PASS " if cond else "FAIL ") + name + (f"  {extra}" if extra else ""))

s, r = post({"model": model, "input": "hello world"}); check("text", s == 200 and len(r["data"][0]["embedding"]) == 768 and r["usage"]["prompt_tokens"] == 4, r.get("usage"))
t = r["data"][0]["embedding"]; check("unit norm", abs(math.sqrt(sum(x * x for x in t)) - 1) < 1e-4)
s, r = post({"model": model, "input": ["a cat", "a dog", "quarterly revenue"]}); check("text batch", s == 200 and [d["index"] for d in r["data"]] == [0, 1, 2])
v = [d["embedding"] for d in r["data"]]; check("batch semantics", cos(v[0], v[1]) > cos(v[0], v[2]), f"cat~dog {cos(v[0], v[1]):.3f} > cat~revenue {cos(v[0], v[2]):.3f}")
s, r = post({"model": model, "input": ["a cat"]}); check("batch == single", cos(r["data"][0]["embedding"], v[0]) > 0.9999)
s, r = post({"model": model, "input": "hello world", "encoding_format": "base64"}); raw = base64.b64decode(r["data"][0]["embedding"]); f = struct.unpack("<768f", raw)
check("base64", s == 200 and cos(f, t) > 0.99999)
s, r = post({"model": model, "input": [{"type": "image_url", "image_url": {"url": uri(image, "image/png")}}]}); check("image", s == 200 and len(r["data"][0]["embedding"]) == 768, r.get("usage"))
im = r["data"][0]["embedding"]
s, r = post({"model": model, "items": [{"image": uri(image, "image/png")}]}); check("image via items", s == 200 and cos(r["data"][0]["embedding"], im) > 0.9999)
s, r = post({"model": model, "input": [{"type": "input_audio", "input_audio": {"data": base64.b64encode(open(wav, "rb").read()).decode(), "format": "wav"}}]}); check("audio", s == 200 and len(r["data"][0]["embedding"]) == 768, r.get("usage"))
au = r["data"][0]["embedding"]
s, r = post({"model": model, "input": [{"type": "video", "frames": [uri(p, "image/png") for p in frames]}]}); check("video", s == 200 and len(r["data"][0]["embedding"]) == 768, r.get("usage"))
s, r = post({"model": model, "input": ["Hello world. This is a test of the embedding model with spoken audio.", "a recipe for chocolate cake"]}); tx = [d["embedding"] for d in r["data"]]
check("audio is closest to its transcript", cos(au, tx[0]) > cos(au, tx[1]), f"{cos(au, tx[0]):.3f} vs {cos(au, tx[1]):.3f}")
s, r = post({"model": model, "items": [{"text": "text"}, {"image": uri(image, "image/png")}, {"text": "more text"}]}); check("mixed items keep their order", s == 200 and [d["index"] for d in r["data"]] == [0, 1, 2] and cos(r["data"][1]["embedding"], im) > 0.9999)
s, r = post({"model": model, "items": [{"text": "a photo", "image": uri(image, "image/png")}]}); check("text + image in one item", s == 200 and r["usage"]["prompt_tokens"] > 270, r.get("usage"))
s, r = post({"model": model, "input": "hello world", "dimensions": 128}); check("dimensions", s == 200 and len(r["data"][0]["embedding"]) == 128 and abs(math.sqrt(sum(x * x for x in r["data"][0]["embedding"])) - 1) < 1e-4)
s, r = post({"model": model, "input": "one two three four five six seven eight", "max_length": 5}); check("max_length", s == 200 and r["usage"]["prompt_tokens"] == 5, r.get("usage"))
for name, body in [("empty list", {"input": []}), ("missing input", {"model": model}), ("bad format", {"input": "x", "encoding_format": "hex"}), ("remote url refused", {"input": [{"type": "image_url", "image_url": {"url": "http://example.com/a.png"}}]}),
                   ("corrupt image", {"input": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]}), ("not wav", {"input": [{"type": "input_audio", "input_audio": {"data": "AAAAAAAAAAAAAAAAAAAA"}}]}),
                   ("two images", {"input": [{"type": "image_url", "image_url": {"url": uri(image, "image/png")}}, {"type": "image_url", "image_url": {"url": uri(image, "image/png")}}]})]:
    s, r = post(body); check("error: " + name, s == 400 and "error" in r, r.get("error", {}).get("message", "")[:70])
s, r = post({"model": model, "input": "word " * 20000}); check("long text is truncated to 8192 tokens", s == 200 and r["usage"]["prompt_tokens"] == 8192, r.get("usage"))
print("ALL PASS" if ok else "SOME FAILED"); sys.exit(0 if ok else 1)
