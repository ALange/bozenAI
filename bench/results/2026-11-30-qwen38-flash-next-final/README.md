# Qwen3.8-Flash-Next (oQ6e-mtp): bozenai vs oMLX, 2026-11-30

Apple M5 Ultra (256 GB). bozenai ran first (`bozenai benchmark --reps 1 --ctx 1024,16384,65536,131072,261120 --gen 200`),
then after a cooldown oMLX was served isolated on a private port (`bench/bench_omlx_isolated.sh`, same arguments).
The longest prompt is 261,120 tokens because oMLX caps this model at 262,144 tokens including the generated ones.

- `bozenai.txt`, `omlx.txt`: raw output of the two runs.
- `bozenai-chart.txt`: what the chart uses. One point differs from `bozenai.txt`: the 1k code prompt measured 1,201 tok/s
  prefill in the head-to-head (a one-off first long-context request); three immediate re-runs gave 4,174 / 4,131 /
  3,507 tok/s, and the first of them (4,174 tok/s prefill, 198.4 tok/s decode) replaces it.
