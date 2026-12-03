#!/usr/bin/env python3
"""Latency of POST /v1/embeddings for texts of increasing length (cold = first request of the process, hot = median after warm-up).
usage: bench_embed.py <base_url> <model id> [--key KEY] [--reps N] [--save out.json] [--cold-only]
The texts are fixed, so two servers can be compared and their vectors checked against each other (--save, then cmp_embed)."""
import sys, json, time, urllib.request, statistics, argparse
ap = argparse.ArgumentParser(); ap.add_argument("url"); ap.add_argument("model"); ap.add_argument("--key"); ap.add_argument("--reps", type=int, default=7)
ap.add_argument("--save"); ap.add_argument("--sizes", default="16,128,512,2048,8192"); ap.add_argument("--images", default="", help="comma-separated image files: latency of image inputs")
a = ap.parse_args()
base = "The quick brown fox jumps over the lazy dog while the cat watches from the window and the rain keeps falling on the roof. "  # ~25 tokens
def text(ntok):  # approx: 1 repeat = 25 tokens
    return (base * (ntok // 25 + 1))
def post(inp):
    req = urllib.request.Request(a.url.rstrip("/") + "/embeddings", data=json.dumps({"model": a.model, "input": inp}).encode(), headers={"Content-Type": "application/json", **({"Authorization": "Bearer " + a.key} if a.key else {})})
    t = time.perf_counter(); r = json.load(urllib.request.urlopen(req, timeout=600)); return time.perf_counter() - t, r
sizes = [int(x) for x in a.sizes.split(",")]
out = {}
print(f"{'tokens':>7} {'prompt_tok':>10} {'cold ms':>9} {'hot ms (median of %d)'%a.reps:>24}")
cold = {}
for n in sizes:   # cold: the very first request of each size, in ascending order (the first one also pays pipeline compile / weight page-in)
    dt, r = post(text(n)); cold[n] = (dt, r["usage"]["prompt_tokens"]); out[n] = r["data"][0]["embedding"]
for n in sizes:
    ts = [post(text(n))[0] for _ in range(a.reps)]
    print(f"{n:>7} {cold[n][1]:>10} {cold[n][0]*1e3:>9.1f} {statistics.median(ts)*1e3:>24.1f}")
# short-text throughput: 1 request with 32 short inputs
inp = [f"short sentence number {i} about cats and dogs" for i in range(32)]
post(inp); ts = [post(inp)[0] for _ in range(a.reps)]
print(f"32 short texts in one request: hot median {statistics.median(ts)*1e3:.1f} ms")
import base64
for path in [p for p in a.images.split(",") if p]:
    mime = "image/jpeg" if path.endswith((".jpg", ".jpeg")) else "image/png"
    item = {"type": "image_url", "image_url": {"url": f"data:{mime};base64," + base64.b64encode(open(path, "rb").read()).decode()}}
    try:
        c, r = post([item]); ts = [post([item])[0] for _ in range(a.reps)]
        out["img:" + path] = r["data"][0]["embedding"]
        print(f"image {path.split('/')[-1]:<18} prompt_tok {r['usage']['prompt_tokens']:>4}: cold {c*1e3:7.1f} ms, hot median {statistics.median(ts)*1e3:7.1f} ms")
    except Exception as e: print(f"image {path}: {e}")
if a.save: json.dump({str(k): v for k, v in out.items()}, open(a.save, "w"))
