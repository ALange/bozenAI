# Qwen3.8-27B: concurrent clients, bozenai `serve --concurrency 8` vs oMLX (max_concurrent_requests = 8)

Same workload as the Flash table (`benchmark --url --clients 1,2,4,8 --per-client 3 --max-tokens 300`, sampled
t=1.0 / top_p 0.95 / top_k 20, thinking off, code + prose alternating). oMLX = isolated private instance (the model is
hidden in oMLX's list; the script now probes it directly). Shared oMLX stopped during both runs.

| clients | bozenai aggregate | oMLX aggregate | bozenai per-req p50 | oMLX per-req p50 | bozenai TTFT p50 / p95 | oMLX TTFT p50 / p95 |
|---|---|---|---|---|---|---|
| 1 | **108.4** | 99.7 | 120.3 | 105.9 | 69 / 70 ms | 146 / 150 ms |
| 2 | **168.2** | 134.7 | 104.2 | 81.5 | 96 / 168 ms | 302 / 395 ms |
| 4 | **229.0** | 199.6 | 61.0 | 58.0 | 95 / 230 ms | 299 / 631 ms |
| 8 | **273.1** | 251.0 | 40.0 | 36.2 | 134 / 540 ms | 332 / 1350 ms |

Round cost by total verify rows (27B, ms): 2:21 4:26 5:27 8:30 | 10:54 16:60 20:63 32:74 — <= 8 rows run on the packed
int4 verify kernels (shared with the single-user path), above that the 32 x 32 x 64 (2 simdgroups) tile GEMM.
