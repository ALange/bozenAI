# Qwen3.8-27B: bozenai vs oMLX, long contexts to 262k (2026-11-29)

Same machine (M5 Ultra), same client (`bozenai benchmark`), same corpora and token counts, temperature 1.0 /
top_p 0.95 / top_k 20, thinking off, 200 generated tokens per point, one pass per (kind, ctx).

- **oMLX**: fresh isolated run (`bench/bench_omlx_isolated.sh`, private port, only this model served, MTP active per
  the log, warm; audit clean: one model load, zero concurrent-batch events). Raw: `omlx-longctx.txt` /
  `bench/results/2026-11-29_1937-isolated-Qwen3.8-27B-Uncensored-MLX/`.
- **bozenai**: local engine, oMLX stopped during the run; build includes the 2026-11-29 staged-NAX verify kernel
  and the multi-row verify attention.

| ctx | oMLX prefill | bozenai prefill | oMLX decode | bozenai decode | bozenai tok/round |
|---|---|---|---|---|---|
| 1,024 | 1,521 | 1,082 | **93.7** | 60.9 (spec) | 2.06 |
| 16,384 | **1,912** | 1,601 | **92.7** | 44.8 (plain¹) | 1.00 |
| 65,536 | **1,553** | 1,152 | **66.2** | 30.4 | 1.00 |
| 131,072 | **1,229** | 822 | **55.4** | 21.5 | 1.00 |
| 262,144 | **864** | 522 | **39.8** | 13.6 | 1.00 |

(tok/s; prefill also tok/s. Prose rows are within a few percent of code on both engines and are in the raw files.)

¹ The spec gate is `ids + max_tokens <= 16384`, so the 16,384-point runs plain; measured at 14,159 (spec on) bozenai
decodes at 47.2 tok/s. oMLX keeps its MTP on at every context — that is the decode gap above 1k, not the attention:
bozenai's plain decode re-reads the whole 12.8 GB of weights per token plus its KV, while oMLX amortises the weight
pass over ~3.9 speculated tokens.

## Reading

- **Prefill: oMLX leads at every measured context** (1.4x at 1k, 1.2x at 16k, growing to 1.65x at 262k — their
  advantage widens with context because the O(L) attention term dominates and their flash tile handles long KV better
  than our BQ=64 kernel; phase-5 item 2, still open).
- **Decode: oMLX leads at every context** (1.5x at 1k with our spec active, ~2x–3x above 16k where our exact-sampling
  speculation is gated off and theirs stays on with greedy verification at 3.85 tok/round).
- The later verify fixes (staged-NAX verify kernel, multi-row verify attention, row-0 query bug) improved bozenai's
  own numbers (code generation 70.1 → 80.1 tok/s, 14k decode 38.3 → 47.2 spec) but do not change the long-context
  picture against oMLX: the remaining gap is (a) their greedy-verify acceptance policy (an exactness trade we have
  deliberately not copied) and (b) their prefill attention tile.
