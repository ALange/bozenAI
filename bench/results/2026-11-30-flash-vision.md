# Qwen3.8-Flash-Next image requests: bozenai serve vs oMLX (isolated), sampled t=1/p.95/k20, 200 tokens, 3 reps

Images: bench/vision_small.png (640x480 -> 300 tokens), bench/vision_medium.png (1037x691 -> 704), bench/vision_large.jpg
(2000x1500 -> ~2950). `benchmark --url ... --image ...` (one warm-up request per image first).

Repeated image, varying text after it (multi-turn about the same picture):

| image | bozenai TTFT p50 (min) | oMLX TTFT p50 (min) | bozenai decode | oMLX decode |
|---|---|---|---|---|
| small | **104 ms** (101) | 253 ms (251) | **164.1** | 149.4 |
| medium | **116 ms** (109) | 163 ms (134) | **166.6** | 131.9 |
| large | 736 ms (**157**) | 720 ms (276) | **158.2** | 125.6 |

Unique text BEFORE the image (`--image-tag-first`):

| image | bozenai TTFT p50 | oMLX TTFT p50 | bozenai decode | oMLX decode |
|---|---|---|---|---|
| small | **255 ms** | 256 ms | **170.8** | 148.0 |
| medium | 327 ms | **190 ms** | **153.3** | 143.8 |
| large | 708 ms | **173 ms** | **151.8** | 127.6 |

oMLX's 173 ms for ~2950 image tokens is far beyond a cold prefill (~5k tok/s): it is reusing the image's KV even though
the text before it changed (it appears to place images ahead of the message text). bozenai keeps the chat template's
content order, so its tag-first numbers are true cold prefills (image features come from the feature cache).

## Update (image-cache boundary before <|vision_end|>; 27B prefix cache + tile GEMM for 9..31-row tails in the vision set)

Repeated image, varying text after it, TTFT p50 / decode p50:

| model | image | bozenai | oMLX |
|---|---|---|---|
| Flash | small | **107 ms / 167.6** | 253 ms / 149.4 |
| Flash | medium | **119 ms / 159.8** | 163 ms / 131.9 |
| Flash | large | **159 ms / 154.6** | 720 ms / 125.6 |
| 27B | small | **74 ms / 107.6** | 316 ms / 92.0 |
| 27B | medium | **88 ms / 102.4** | 242 ms / 88.5 |
| 27B | large | **145 ms / 93.3** | 747 ms / 82.6 |
