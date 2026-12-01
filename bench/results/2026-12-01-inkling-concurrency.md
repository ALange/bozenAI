# Inkling-2-Mini: concurrent clients, bozenai `serve --concurrency 8` vs oMLX (max_concurrent_requests = 8)

Workload: `bozenai benchmark --url ... --clients 1,2,4,8 --per-client 3 --max-tokens 300` (code + prose prompts
alternating, sampled t=1.0 / top_p 0.95 / top_k 20, thinking off). oMLX = isolated private instance
(`OMLX_MAX_CONC=8 bench/bench_omlx_isolated.sh Inkling-2-Mini-Uncensored-MLX-oQ8 ...`), shared oMLX stopped during both
runs. M5 Ultra.

| clients | bozenai aggregate | oMLX aggregate | bozenai per-req p50 | oMLX per-req p50 | bozenai TTFT p50 / p95 | oMLX TTFT p50 / p95 |
|---|---|---|---|---|---|---|
| 1 | **125.1** | 117.2 | 129.5 | 127.2 | 77 / 82 ms | 159 / 173 ms |
| 2 | **177.9** | 115.0 | 102.4 | 61.9 | 149 / 181 ms | 241 / 527 ms |
| 4 | **243.1** | 177.5 | 65.2 | 50.7 | 150 / 346 ms | 520 / 598 ms |
| 8 | **294.4** | 260.2 | 38.7 | 36.6 | 181 / 653 ms | 855 / 1406 ms |

Tuning steps at 8 sequences (`bozenai batch-bench --b 8 --temp 1.0`, decode tok/s aggregate):

| step | 8 seqs | verify ms (16 / 24 rows) |
|---|---|---|
| first working version | 297 | 35 / 83 |
| router + loop controller decode variants up to 64 rows (batch set only) | 303 | 35 / 47 |
| experts: per-pair kernels up to 27 rows, grouped GEMM from 28 | 303 | 35 / 44 |
| batched drafter (draft 5.9 -> 2.8 ms per round) | 330 | 35 / 44 |

Depth 1 wins at 8 sampled sequences (acceptance ~0.6 per draft): 16 rows cost 35 ms, 24 rows 44 ms, 48 rows 58 ms.
Admission of a short prompt: 96 -> 63 ms per request (decode variants for short prefill chunks).
