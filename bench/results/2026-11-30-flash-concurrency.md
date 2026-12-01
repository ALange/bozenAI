# Qwen3.8-Flash-Next: concurrent clients, bozenai `serve --concurrency 8` vs oMLX (max_concurrent_requests = 8)

Workload: `bozenai benchmark --url ... --clients 1,2,4,8 --per-client 3 --max-tokens 300` (code + prose prompts alternating,
sampled t=1.0 / top_p 0.95 / top_k 20, thinking off). oMLX = isolated private instance (`OMLX_MAX_CONC=8
bench/bench_omlx_isolated.sh`), shared oMLX stopped during both runs. M5 Ultra.

| clients | bozenai aggregate | oMLX aggregate | bozenai per-req p50 | oMLX per-req p50 | bozenai TTFT p50 / p95 | oMLX TTFT p50 / p95 |
|---|---|---|---|---|---|---|
| 1 | **172.1** | 147.7 | 202.4 | 169.7 | 135 / 139 ms | 152 / 162 ms |
| 2 | **184.9** | 176.8 | 117.6 | 98.8 | 234 / 269 ms | 212 / 318 ms |
| 4 | **247.7** | 207.4 | 71.9 | 58.9 | 302 / 422 ms | 245 / 499 ms |
| 8 | **282.2** | 225.5 | 40.7 | 29.8 | 468 / 899 ms | 435 / 1340 ms |

Decode-only batched rounds (`batch-bench`, code prompts, depth 2): B=1 13.2 ms, B=4 31.7 ms, B=8 54.0 ms per round
(2.7 tok/round/seq) = 195 / 317 / 378 tok/s. At B=8 the routed experts (~192 of 512 per layer touched, ~25 GB/round)
take ~27 ms = the bandwidth floor.
