# Qwen3.8-27B: bozenai vs oMLX (2026-11-29)

Machine: M5 Ultra, 256 GB, macOS 26. Same client (`bozenai benchmark`) and workload as the oMLX reference run
(`bench/results/2026-11-29-qwen38-27b-reference/`): temperature 1.0, top_p 0.95, top_k 20, thinking off, 400 tokens per
prompt, 6 code + 4 prose prompts. Long-context rows use the code_mixed / novel_en corpora cut to the stated token count.

The oMLX column is that recorded reference run (MTP on, warm, isolated server) — not a new measurement in this session.

## Generation

| engine | code decode | prose decode | ttft | tokens/round |
|---|---|---|---|---|
| oMLX (MTP + sampling) | 127.3 tok/s | 88.5 tok/s | 141 / 139 ms | 3.85 |
| bozenai, temp 1.0, sampled speculation (final) | **70.1** | **64.7** | 191 ms | 2.28 |
| bozenai, temp 1.0, no speculation | 52.8 | 52.9 | 179 ms | 1.00 |
| bozenai, greedy + speculation | 69-86 | 69.8 | — | 2.7-3.4 |

Sampled speculation is exact (draft `d` is accepted with probability `min(1, p(d)/q(d))`, otherwise the next token is
drawn from `max(0, p-q)`; a unit test checks the resulting distribution against the target to < 0.01 over 400k draws, and
the greedy path is byte-identical to plain decoding). It buys +33 % code / +14 % prose over unspeculated sampling.

Sampling is drafted greedily (a one-hot `q`, so acceptance is simply `u <= p(draft)` and a rejection draws `p` without
that token — no CPU cost), and the depth adapts with qwen4_exp's EMA rule (start 3, close to 2 when fewer than 2 of 3
drafts keep being accepted). Depth sweep (greedy, same prompt): 2 → 71.1 tok/s, 3 → 69.5, 4 → 62.0; the chained drafts
degrade faster than the extra verify row costs.

**Why it does not beat oMLX yet — two measured numbers.**

1. **The verifier costs 33 ms where 12.2 ms is the weight-read floor.** A round is verify 33 + drafts 4 + rollback 0.5 +
   commit 2.8 ms, so ~2.3-2.7 tokens per 41 ms. The pass is *ALU*-bound, not bandwidth-bound: 1 row gets 723 GB/s
   (17.7 ms), 4 rows cost 1.9x because the 4-bit dequant + multiply per weight is done in the SIMT lanes. Every
   tensor-unit alternative measured worse: a short-tile GEMM (bm 8-32, bn 8-32, bk 128-256) is 74-83 ms — `matmul2d`
   needs the dequantized weights staged in threadgroup memory, and with `bn` that small the grid keeps its width but the
   staging traffic dominates; a 4-way accumulator split (to break the FMA dependency chain) cost 22 % from register
   pressure and was reverted.
2. **Exact sampling costs tokens per round.** Our acceptance is `p(draft)` ≈ 0.6 per position (2.28-2.7 tokens/round);
   oMLX reports 91.8 % draft acceptance / 3.85 tokens per round, which is the *argmax match* rate — i.e. it verifies
   greedily even when sampling, which is faster and not distribution-exact. We keep the exact path.

Reaching 127 tok/s needs the verifier at ~15 ms: a 4-bit tensor-core matmul that consumes the packed weights directly
(the M5 NAX path, `mlx/include/mlx/backend/metal/kernels/fp_quantized_nax.h` in the shipped headers, is exactly that
kernel). Not attempted here — it is a new kernel family, not a tuning change.

## Long context (prefill = time to first token, decode = tokens/s after it)

| ctx | bozenai prefill | oMLX prefill | bozenai decode | oMLX decode |
|---|---|---|---|---|
| 2,352 | **1,484** | 1,526 (at 1k) | 55.3 (spec) | 106 |
| 6,052 | **1,688** | — | 38.3 (spec) / 56.0 (plain) | — |
| 14,159 | 1,627 | 1,916 (at 16k) | 51.8 (spec) | 77 |
| 32,052 | 1,437 | 1,551 (at 65k) | 27.1 (spec) / 42.5 (plain) | — |
| 64,052 | 1,646 | 1,551 (at 65k) | 34.8 (plain) | 70 |
| 259,052 | **526** | 869 (at 262k) | 17.9 (plain) | 40.9 |

- Prefill is at or near oMLX up to ~32k and 40 % behind at 262k: the O(L) attention term is twice the matmul FLOPs
  there and our flash tile only runs at BQ=64 (`attn_flash` is *wrong* for BQ < 64 — the matmul2d destination layout);
  a better-tiled kernel is the fix.
- Speculation is disabled above 16k (`spec_ctx` in `arch/qwen35/mod.rs`): measured tied at 14k and a loss from 32k,
  because a verify round pays R full KV reads (the per-row split-K decode) while plain decoding pays one.
- Decode at 262k is KV-bound: 17 GB of KV per token at 570 GB/s.

## Determinism / correctness baseline

`bozenai q35-test` against the mlx-vlm goldens: layer 0 rel_rms 4.7e-4 growing linearly to 3.3-3.9e-2 at layer 63, greedy
ids identical on all four prompts, logits top-5 matching. Speculative output is byte-identical to plain greedy on every
prompt tried.
