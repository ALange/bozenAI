# Concurrent image requests: bozenai `serve --concurrency 8` vs oMLX (max_concurrent_requests = 8)

Workload: `bozenai benchmark --url ... --image bench/vision_small.png,bench/vision_medium.png,bench/vision_large.jpg
--clients 1,2,4,8 --per-client 3 --max-tokens 300` (client c's request i describes image (c + i) mod 3, a unique tag
after the image, sampled t=1.0 / top_p 0.95 / top_k 20, thinking off). Images: 640x480 / 1037x691 / 2000x1500
(about 300 / 700 / 2,900 image tokens on the Qwen models). oMLX = isolated private instance
(`OMLX_MAX_CONC=8 bench/bench_omlx_isolated.sh <model> ...`), shared oMLX stopped during all runs. M5 Ultra.

Aggregate tok/s (TTFT p50) at 1 / 2 / 4 / 8 clients:

| model | oMLX | bozenai |
|---|---|---|
| Qwen3.8-Flash-Next | 116.8 / 149.7 / 160.8 / 203.5 (376 / 336 / 542 / 790 ms) | **146.3 / 179.6 / 233.6 / 277.0** (137 / 208 / 266 / 454 ms) |
| Qwen3.8-27B | 82.8 / 131.0 / 183.6 / 223.0 (173 / 336 / 479 / 660 ms) | **96.8 / 153.2 / 215.4 / 240.2** (79 / 123 / 125 / 141 ms) |
| Inkling-2-Mini | 114.0 / 124.5 / 164.5 / 242.1 (185 / 306 / 508 / 1238 ms) | **123.8 / 181.6 / 244.4 / 286.8** (71 / 106 / 124 / 172 ms) |

With the tag BEFORE the image (`--image-tag-first`, so no prefix cache can reuse the image's KV) oMLX's numbers stay
the same (27B: 83.3 / 130.6 / 179.5 / 222.0, TTFT p50 199 ms, p95 320 ms), while a 2,944-token 27B prefill alone
needs about 1.5 s of compute: oMLX evidently places the image ahead of the text and reuses its KV in both modes. Ours
in that mode (full image prefill every request): Flash 131 / 160 / 199 / 222, 27B 78 / 121 / 124 / 154, Inkling
110.5 / 155 / 204.5 / 240.

Correctness: answers through the batcher describe the right image with 4 requests in flight (3 images + text); text
output of all three batchers is identical to the previous build (`batch-test`); Inkling image answers are identical
to single-request ones with a fixed depth.
