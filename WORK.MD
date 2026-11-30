# WORK: Qwen3.8-27B (`qwen3_5`) — add the architecture, then beat oMLX

> Live state of this work. Update after every step. This file covers **only** the 27B re-add; `PLAN.md` still describes
> the (finished) per-architecture restructure and the earlier removal of GLM / 27B — the "27B was removed" lines there are
> superseded by this file.

## SCOREBOARD (latest, 2026-11-30; reference workload, oMLX stopped; oMLX = fresh isolated run)

| | code gen | prose gen | TTFT | prefill 1k / 16k / 64k / 128k / 262k | decode code 1k / 16k / 64k / 128k / 262k |
|---|---|---|---|---|---|
| oMLX | 130.8 | 89.9 | 142 ms | 1,521 / 1,912 / **1,553** / **1,229** / **864** | 93.7 / 92.7 / 66.2 / 55.4 / 39.8 |
| bozenai (session start) | 80.1 | 62.4 | 185 ms | 1,082 / 1,601 / 1,152 / 822 / 522 | 60.9 / 44.8 / 30.4 / 21.5 / 13.6 |
| **bozenai now** | **142.9** | **95.4** | **66 ms** | **2,033** / **1,940** / 1,544 / 1,148 / 761 | **118.0** / **94.1** / **74.3** / **68.6** / **56.7** |

Prose long-context decode (oMLX in brackets): 1k 87.1 (82.6), 16k 68.8 (72.6), 64k 70.6 (62.0), 128k 53.7 (48.2),
262k 41.5 (34.6). Ahead everywhere except long prefill (16k -10 %, 64k -14 %, 128k -18 %, 262k -24 %) and 16k prose
decode (single 200-token sample, -5 %). Long prefill = the GEMM gap below + MTP priming (~3 %).

## Prefill GEMM vs MLX (2026-11-30): the measured gap and what was tried

MLX's `quantized_matmul` (the bundled oMLX MLX, 2048 rows) runs 118-129 TFLOP/s on our shapes (gate/up 2.84 ms);
our `qgemm` 92-107 (3.51 ms). That is the long-prefill gap (oMLX's prefill is plain W4A16).
- **`qmm_tgp`** (qgemm.metal; MLX `qmm_t_nax_tgp_impl` design: 64x64 tile, 2x2 simdgroups each 32x32 of 16x16
  fragments, activations loaded straight from device into fragments, weights dequantized once into a padded TG tile,
  16x32x16 simdgroup ops): bit-identical to qgemm, 1.02-1.16x on the K = 5120 shapes, 0.90x on down (K = 17408).
  Routed for K <= 5120 at >= 1024 rows (`Q35_NO_QTGP=1` off): 16k prefill 1,708 -> 1,720. Bench: `QT=1 [QT_CFG=..]`.
- Bisect (`QT_DEFS=#define QT_NODEQ 1`): without the weight dequant + its loads qmm_tgp reaches 127 TFLOP/s = MLX.
  So the remaining 20 % is the weight-tile path (loads / dequant latency), not the tensor side.
- Measured dead ends: tile sweeps of qgemm (64/128 tiles 0.7-0.9x, the big-matmul2d op needs 256x64x256),
  double-buffered qgemm weight tile (`Q35_GEMM_DEFS=#define DBUF 1`: no change), MLX's shift-free nibble dequant (no
  change: the compiler already did it), **`qnax_gemm`** (native-int4 tensor operand on the packed copies, per-group
  fold, `QG=1`): ~75 TFLOP/s (one K=64 op per group + the fold) - kept for reference, not routed.
- **Weight-tile path fixed (2026-11-30, later):** (1) one uint4 load per 32 codes when the row is 16-byte aligned
  (`QT_V4`, +1 %); (2) **software-pipelined weight path** (`QT_PF`, default when each thread owns one 32-value job,
  `QT_NO_PF=1` off): the next K step's codes + scale/bias are fetched into registers right after the dequant barrier,
  so the device latency hides behind this step's MMAs: +7 % (gate/up 3.27 -> 3.06 ms, 119.5 TFLOP/s at 64x64).
  (3) tile **64x32x64, 2x1 simdgroups** (64 threads) is best on every shape: 1.01-1.12x over the old routing at 2048
  rows incl. down (K = 17408: 3.33 vs qgemm 3.41 ms), and 1.05-2.2x at 32..512 rows over qverify/qgemm. Now routed
  for every 4-bit g64 projection with n % 32 == 0 at t >= 32 (`Q35_NO_QTGP=1` = old routing). Bit-identical, goldens
  4/4 PASS. MLX still 2.84 ms on gate/up vs our 3.15.
- **Pipelined GDN prefill recurrence** (qwen35 copy `msl/gdn_pipe.metal` of the oMLX kernel-P design: 12-token
  blocks, 8 lanes per value row, next block prefetched; T >= 64 without snapshots, `Q35_GDN_PIPE=0` off): goldens 4/4
  PASS (logit rel_rms equal or lower, math 1.40e-1 -> 1.29e-1), verify-diff 4/4 + 5/5, cargo test 9/9.
- Warm A/B (benchmark --ctx 1024,4096): old routing 1,828 / 1,883 tok/s; + qmm_tgp 64x32 1,960 / 1,987; + GDN pipe
  2,015 / 2,044. A repeat run: 1k 1,952, 16k 1,888 (oMLX 1,521 / 1,912). The first full long-context run after the
  change read 1k 1,228 / 16k 1,781 - an outlier (the repeated 1k point the same session ran 1,952); being re-measured.
- **Per-request cache sizing** (`generate`): KV + MTP caches were allocated for the full `--ctx` on every request
  (~300 ms at 262k: a 1k prompt ran 1,241 tok/s in a 262k-context run vs 1,952 otherwise). Now sized to prompt +
  max_tokens + 64 (capped at ctx): 1k prefill 2,020 tok/s with a 131k context in the same run.
- GEMM dead ends (2026-11-30): uint4 TG stores (`QT_ST4`), TG row pad 0/16 (`QT_PAD`), threadgroup swizzle for
  L2 reuse (`QT_SWZ` 4/8/32) - all within noise or slower. End-to-end runs vary +-5 % (same config 1,676-1,936 at
  16k), so kernel decisions are taken on in-process interleaved microbenches.
- **`attn_fa`: register-resident prefill flash attention** (attn_flash.metal; MLX steel-attention NAX style; default,
  `Q35_FLASH_V1=1` = the matmul2d kernel): 8 simdgroups = 4 x 16 query rows x 2 head-dim halves; Q in registers;
  per 32-key block a partial S over 128 dims (16x32x16 ops, K straight from the cache into fragments), the halves
  swap partials through 16 KB of TG memory (a+b == b+a, identical S in both), online softmax on the fragments
  (row max/sum by shuffle_xor 1, 8; the S destination layout IS the P left-operand layout), O (16x128 fp32) += P V with
  V as non-transposed fragments (layout confirmed by `QVP_DEFS="#define QVP_TR false" qverify-probe`).
  `Q35_BA_CMP=1 Q35_BA_PF=2048 q35-bench-attn` (random K/V): 1.50-1.59x the old kernel (8k ctx 4.52 vs 7.10 ms/layer,
  80 TFLOP/s), rel_rms vs attn_simple 5.0e-4 (old 5.2e-4). Goldens 4/4 PASS, verify-diff 4/4 + 5/5, attn-row-test 0,
  qverify-unit 0, cargo test 9/9. Dead ends: double-buffered exchange (32 KB TG -> 1.15x), skipping the O rescale
  when no max moved (branch costs more, 1.37-1.46x).
- Long context after attn_fa + cache sizing (code; oMLX in brackets): prefill 1k 2,033 (1,521), 16k 1,940 (1,912),
  64k 1,544 (1,553), 128k 1,148 (1,229), 262k 761 (864); decode 118.0 / 94.1 / 74.3 / 68.6 / 56.7 (all ahead).
- attn_fa bisect (32k ctx, 2048 rows, 20.4 ms/layer): K or V cache-resident -4 / -13 %, no S exchange -1 %, no exp
  -2 %; without the QK ops 12.4 ms, without the PV ops 12.4 ms, without both 4.8 ms -> MMA-issue bound (each loaded
  K/V fragment feeds ONE 16-row op). Dead end **`attn_fa4`** (`Q35_FA4=1`: 2 x 32 rows x 4 dim quarters, every fragment
  feeds two ops, 4-way exchange): correct but 0.5x (Q in registers) / 0.6x (`FA4_QDEV`, Q re-read) of attn_fa.
- **MLX's own SDPA measured** (bundled oMLX MLX, `mx.fast.scaled_dot_product_attention`, causal, 2048 q rows at the
  end of L keys, 24/4 heads, d 256): 8k 4.89 ms (73.7 TFLOP/s), 32k 22.45 (71.2), 131k 98.6 (66.4), 262k 205.1 (64.1).
  Ours (`attn_fa`): 4.52 / 20.3 / 83.8 / 168.6 ms = **1.08-1.22x faster than MLX**. Attention is no longer the gap.
  MLX's metallib has `bq64_bk32_bd256_wm4_wn1` (= our `attn_fa1` layout, 16 rows x all 256 dims per simdgroup,
  `Q35_FA=1`): in our hands 0.4-0.6x of attn_fa (O 128 floats/thread spills). Also dead: V prefetch before the
  softmax (`FA_VPF`, -4 %), `max_total_threads_per_threadgroup` hint (no change).
- **MTP priming cost measured** (`BOZEN_PRIME_TIME=1`, per 4096-row chunk): 36 ms at the prompt start -> 104 ms at 49k
  (its attention over the whole prompt): ~2.5 % of a 64k prefill, ~4 % at 262k. oMLX primes the same way.
  NOTE: speculation (and priming) is off for max_tokens <= 8 - an A/B with `--gen 8` measures nothing.
- **Measurement noise**: the same 131k prefill ran 104.6 s and 120.8 s back to back (both without priming): long runs
  drift up to 15 % (thermal). Long-context comparisons need same-session interleaved runs of both engines.
- **Same-day head-to-head #1 (2026-11-30 09:46, oMLX isolated FIRST, bozenai right after; `--reps 1 --gen 200`;
  results in bench/results/2026-11-30_0946-isolated-...)**, oMLX / bozenai:
  generation code 124.4 / **137.7**, prose 91.2 / 91.2, TTFT 142 / **70** ms;
  code prefill 1k 1,496 / **1,907**, 16k **1,913** / 1,683, 64k **1,542** / 1,380, 128k **1,135** / 1,071,
  262k **796** / 746; code decode 96.4 / **113.4**, 86.7 / **103.0**, 72.7 / **93.2**, 55.6 / **63.5**, 37.2 / **57.4**;
  prose prefill 1k 1,491 / **1,789**, 16k **1,662** / 1,550, 64k **1,407** / 1,283, 128k **1,126** / 1,027, 262k
  **807** / 736; prose decode 72.9 / **82.1**, 69.4 / **72.5**, 60.4 / **64.5**, 50.8 / **58.8**, 36.3 / **47.9**.
  Order bias suspected: bozenai ran after 50 min of load and its 16k prefill was 13 % under its own earlier-today
  1,940. A reversed-order run (bozenai first, 10 min cooldowns) is the control.
- **Head-to-head #2 (reversed order: bozenai FIRST after a 10 min cooldown, then 10 min, then oMLX isolated;
  bench/results/2026-11-30_1059-isolated-...)**, oMLX / bozenai: generation code 131.0 / **144.5**, prose 91.3 / **91.7**,
  TTFT 142 / **66** ms; code prefill 16k 1,906 / **1,940**, 64k **1,554** / 1,544, 262k **852** / 782; code decode
  88.8 / **108.3**, 72.1 / **80.3**, 38.6 / **54.0**; prose prefill 16k **1,766** / 1,606, 64k **1,477** / 1,305, 262k
  **828** / 741; prose decode 73.5 / **107.6**, 56.7 / **65.7**, 34.7 / **43.4**.
  Run order moved our 16k code prefill 1,683 -> 1,940 (oMLX barely moved: 1,913 -> 1,906). Within ONE run our prose
  prefill (measured after the code points) is 10-17 % under code at the same length, oMLX's 2-8 %; in a short run
  (`--ctx 1024,1024,16384`) code and prose 16k were identical (1,888 / 1,887) -> bozenai slows down more under
  sustained load (higher GPU power draw -> more throttling?). Real remaining gap: long prefill under sustained load,
  262k -8 % (code) to -10 % (prose).
- **GEMM gap vs MLX, re-measured back to back** (bundled MLX 0.32.5, 2048 rows): MLX gate/up 2.88 ms (127 TFLOP/s),
  down 2.86 ms (127), qkv 1.71 ms (126); ours (qmm_tgp 64x32x64 2x1) 3.24 / 3.42 / 1.91 ms (107-113). Gap 12-19 %.
  A Metal capture (`mx.metal.start_capture`) shows MLX dispatches
  `affine_qmm_t_nax_..._bm_64_bn_64_wm_4_wn_1` = `qmm_t_nax_staged_impl` (64x64x64, 4 simdgroups x 16 rows x 64 cols,
  double-buffered weight tile, one barrier per K step, next step's words + activations prefetched into registers).
  - Our port **`qmm_stg`** (qgemm.metal, `QS=1 q35-bench-qverify`): bit-identical, but 0.67-0.73x of qmm_tgp
    (lambdas -> macros changed nothing). Not routed.
  - MLX's own source flattened (headers inlined) and compiled by our runtime (dev hook `Kernels::qmm_mlx_dev`,
    `Q35_MLXQ_SRC=<file> QS=1`): the tgp variant (`bm64 bn64 wm2 wn2`) is bit-identical to ours and 0.88-0.98x of it;
    the staged variant runs at 106-129 TFLOP/s but its output is WRONG in our harness (rel_rms 1.4 = uncorrelated,
    uniform over simdgroups / column blocks; exact weight offsets, a de-punned TG store - no change). Inside MLX the
    same kernel is correct (rel_rms 1.7e-3 vs dequant+matmul at 8/64/2048 rows). 127 TFLOP/s is also exactly our
    no-dequant bisect number, so the runtime-compiled staged kernel is most likely skipping its dequant somehow.
    Unresolved; the offline-compiled metallib (no `metal` toolchain installed here) may simply generate better code.
  - Also dead: PF for 16-value jobs (64x64x32 2x2 0.95-0.98x, 64x32x32 0.84-0.94x).
- MLX staged kernel compiled by us is wrong at every M (64/256/2048), loader template order and indexing checked -
  dead end without the offline toolchain.
- **128-row qmm_tgp tile** (128x32x64, 4x1 simdgroups; PF now also handles 16-value jobs): bit-identical, 1.02-1.03x
  at 2048 rows on every shape (gate/up 3.24 -> 3.13 ms, 116.5 TFLOP/s), 0.97-1.01x at 512-1024 rows, loses at 128
  -> routed for t >= 1536 (`Q35_NO_QT128=1` off). Goldens 4/4 PASS. End-to-end 16k A/B within noise (1,896-1,954).
  Dead: 128x32x64 2x1 (0.56-0.69x, spills), 128x32x128 (0.78-0.83x), 128x64x64 4x2 (0.93x).
- Next for prefill: >= 128k is attention-bound (262k: ~170 s of 345 s at 80 TFLOP/s; parity needs ~95+). Ideas left:
  a 32-row-per-simdgroup tile with O spilled to TG memory, or GQA-shared K/V across the 6 q heads in one
  threadgroup; the rest of the GEMM gap (MLX 2.84 vs 3.15 ms on gate/up); MTP priming (~3 %).

## One-command-buffer speculative round + reduced-vocabulary draft head (2026-11-29, night)

- **`spec_generate_fused`** (`spec.rs`, default; `BOZEN_SPEC_V1=1` = old loop, also used for top_k > 64): ONE command
  buffer and ONE host wait per round — [GDN rollback if a draft was rejected] [MTP commit over the a+1 accepted rows ->
  lm_head -> top-k -> GPU-sampled first draft + its q] [chained MTP steps reading their token from the GPU-written id
  buffer] [verify -> per-row top-k]. The host only decides acceptance (same exact test). `draft_pick` (qwen35 misc.metal)
  samples on the GPU from exactly the q it records. `Model::encode_verify` / `verify_tokens` split out of
  `forward_verify_ex`. Greedy check: output AND every round's drafts / verify tokens identical to the old loop.
  Measured (reps 2): fused 110.7 / 85.7 vs old loop 108.2 / 79.2 (code / prose).
- **Reduced-vocabulary draft head** (`DraftVocab` in mtp.rs, `BOZEN_DRAFT_VOCAB`, default 65536; 0 = full lm_head): the
  4-bit lm_head rows of the 65536 most frequent tokens (Flash's `draft_ranking`, cached as
  `~/.cache/bozenai/<model>/draft_rank_v1.bin`), plus a row -> id map applied in `draft_pick` / `cand_map`. Exact (tokens
  outside it have q = 0). Round 30.6 -> 29.4 ms; **111.0 code / 89.9 prose** (vs 107.3 / 81.1 with the full head in the
  same session; oMLX 130.8 / 89.9). 32768 rows is too small (2.43 tok/round, prose 76.6).
- **Bug fixed**: `attn_gqa`'s 64-row tile with the hi/lo P split needs 33.5 KB of threadgroup memory (> 32 KB) — any 6..10
  row batch (e.g. the profiler's 8-token warm-up) failed to compile; GQA is now limited to <= 5 rows (32-row tile).
- **Prefill flash bisect, refined** (`FLASH_HALF_O` diagnostic): halving the O tile saves exactly half of O's cost, so it is
  NOT register pressure; P.V (V read row-major through a non-transposed matmul2d operand) is ~59 % of a block and S ~38 %.
  Candidates: a V^T cache layout, or MLX's head-dim-split (WN=2) structure.
- Checked and ruled out: MTP-head dilution at long prompts (104k-token prompt drafts as well as its own 7k tail: 1.95 vs
  1.83 tok/round); `attn_prep` (25 us, ~1.4 % of a round).

## Session end state (2026-11-29, late) — what is left, in measured order

All gates pass: `cargo test --release` 9/9, `q35-test` 4x PASS, `qverify-unit` 0 wrong, `attn-row-test` 0/49152,
`q35-gqa-test` 1.07e-3 (better than the SIMT kernel vs fp64), `verify-diff` 4/4.

Added since the scoreboard below:
- **Depth controller** (`spec.rs`): oMLX's expected-tokens-per-time rule over depths 1..4 (per-position acceptance EMAs,
  per-depth round-time EMAs, a neighbour probe every 16 rounds); `BOZEN_SPEC_DEPTH` pins. Fixed depths measured:
  2 -> 106.1 / 89.1, 3 -> 108.9 / 85.6, 4 -> 104.5 / 66.0 (code / prose); controller 108.4 / 86.3. Run-to-run noise is
  +-5 %, so it is roughly the best fixed depth per text kind, not more.
- **Measured dead end: INT8-activation dense GEMM** (`dense_a8f` + looping `act_quant`, qwen35 copies, `q35-bench-a8`):
  0.95x the bf16 `qgemm` at 4096 rows on every shape (both run ~107 T(FL)OPS — the bf16 GEMM is already at ~88 % of
  the bf16 tensor peak, the fragment-direct int8 kernel is bound by its SIMT operand construction), rel_rms 6.1e-3.
  Not routed. A real int8 win needs a different operand path (tensor-loaded int8 tiles), not this kernel.
- **Prefill flash attention** (`q35-bench-attn` with `Q35_BA_PF=4096`): ~59 -> 63.5 TFLOP/s (O-rescale skipped when no
  row max moved; padded score rows — the padding changed nothing). Bisect at 64k (`Q35_FLASH_DEFS=FLASH_NO_S|NO_SM|NO_O`):
  full 100 ms/layer, without softmax 33, without S 62, without O 41, none 17 — super-additive, i.e. the per-block chain
  (cooperative-tensor element loops, TG round trip of S, 3 barriers, 64 live fp32 O values/thread) is the wall, not
  the math. Tile sweeps (BKV 32, SG 4/16) are all worse. **Fix = rewrite in MLX's register-resident steel-attention style**
  (S kept in fragments, softmax on fragments with the known NAX layout — `qverify-probe` has the 16x32x16 layout).
  This is the >= 64k prefill gap (oMLX 1.35-1.65x there).

Next, in order: (1) flash-attention rewrite (long-context prefill); (2) the verify round — GPU-resident loop (one sync
per round), deferred GDN commit instead of per-row 3.1 MB snapshots, fused GDN prework (conv+SiLU+norms); (3) 128k
decode tok/round is oddly low (1.65 vs 2.4 at 262k) — check MTP prompt seeding at very long prompts; (4) per-element
dequant in `qmv_mt` (MLX-faithful verify) and its cost.

## Scoreboard after steps 1-5 (2026-11-29, latest; reference workload, oMLX stopped, oMLX = fresh isolated run)

| | code gen | prose gen | TTFT | prefill 1k / 16k / 32k / 128k / 262k | decode code 1k / 16k / 64k / 128k / 262k |
|---|---|---|---|---|---|
| oMLX | **130.8** | **89.9** | 142 ms | 1,521 / **1,912** / — / **1,229** / **864** | **93.7** / **92.7** / **66.2** / **55.4** / 39.8 |
| bozenai (session start) | 80.1 | 62.4 | 185 ms | 1,082 / 1,601 / 1,448 / 822 / 522 | 60.9 / 44.8 / 30.4 / 21.5 / 13.6 |
| **bozenai now** | 109.2 | 85.6 | **75 ms** | **1,721** / 1,737 / 1,593 / 821 / 521 | 89.5 / 77.3 / 60.0 / 38.0 / **39.6** |

Latest change: online softmax of both flash kernels spread over 4-8 threads per row with shuffle reductions (was: 64
threads, serial 64-column loops) — prefill 16k 1,641 -> 1,737, 32k 1,448 -> 1,593; GQA 262k 1 row 1,339 -> 1,241 us,
5 rows 1,822 -> 1,518 us (`FLASH_SERIAL_SOFTMAX` define = old). Goldens 4x PASS.

Next by measured value: INT8-activation prefill GEMM (16k prefill is GEMM-bound: 0.58 ms/token = 54 GFLOP at ~95 TF),
then prefill attention for >= 128k, then the verify round (GPU-resident loop, deferred GDN commit, fused GDN prework).

## Step 5 (2026-11-29): tensor-unit GQA decode/verify attention — speculation at every context

`q35-bench-attn` (synthetic KV, one layer) showed the SIMT decode kernels far from bandwidth: `attn_decode` (1 row)
~315 GB/s at every context (54 ms of the 73 ms/token at 262k), and the "KV-once" multi-row verify kernel scaling
linearly with the row count (5 rows at 32k: 2.4 ms = 56 GB/s) — one simd_sum per key per head, one simdgroup per row.

**`attn_gqa_partial` + `attn_rows_combine`** (`kernels/qwen35/msl/attn_flash.metal`, `Kernels::attn_gqa`): one
threadgroup per (key chunk, kv head); the query tile is the 6 q heads x R rows sharing the kv head, ordered
`i = g*R + r` so the head-major q `[NQ][R][HD]` is one contiguous block; S = Q K^T and O += P V on the tensor units
(64-key blocks, online softmax in log2 space), causal per row, split-K + combine. P is split into two bf16 pieces
(hi + lo, two P.V accumulates) — fp32-accurate P like MLX's decode `sdpa_vector`; with plain bf16 P the haiku golden
flipped a near-tie at token 2 (`GQA_P_BF16` define = old behaviour). Tile: 16 rows / 4 simdgroups for 1-2 query rows,
32 / 4 for 3-5 (`Q35_GQA_TILE=qm,sg`), chunk ~L/192 keys (`Q35_GQA_CHK`). Routed for decode (t = 1) and verify
(t <= 10) in the backbone and the MTP head; `Q35_NO_GQA=1` = old SIMT kernels.

| ctx (one layer) | SIMT 1 row | GQA 1 row | SIMT multi-row 5 rows | GQA 5 rows |
|---|---|---|---|---|
| 16k | 205 us | 139 us | 1,063 us | 210 us |
| 262k | 3,387 us | 1,339 us | — | 1,822 us |

Accuracy vs an fp64 exact reference (`q35-gqa-test`, random q/k/v, ctx 37..19000, 1/3/5 rows): GQA 1.64-1.66e-3,
SIMT 1.66-1.69e-3 (bf16-output floor ~1.1e-3) — the new kernel is slightly MORE accurate. Gates: 4x golden PASS,
`verify-diff` 4/4, `q35-gqa-test` pass.

**Speculation cap removed** (`BOZEN_SPEC_MAX_CTX` restores one): extra verify rows are now ~free, so speculation wins
everywhere (code, 200 tokens): 16k 47.3 plain -> **77.3** spec (was 45.3), 64k 39.0 -> **60.0** (was 30.4; oMLX 66.2).
Also: verify-attention partials sized for 262k (`ATTN_ROWS_CHUNKS = 2048`, ~250 MB).

## Steps 1-2 progress (2026-11-29, later): 101.8 code / 78.7 prose, TTFT 75 ms, 1k prefill 1,762 tok/s

Fresh isolated oMLX reference (`bench/results/2026-11-29_2047-isolated-Qwen3.8-27B-Uncensored-MLX/`, private
one-time-key instance, clean audit): **code 130.8 / prose 89.9 tok/s, TTFT 142 / 140 ms** (supersedes 127.3 / 88.5).

| change | effect (reference workload) |
|---|---|
| `gemv_bf16_mr`: bf16 head matvec loads each weight row once per 8 input rows (bit-identical) | commit 2.8 -> 1.9 ms/round |
| `mt_qmv_cfg`: multi-row matvec geometry `rt=2,nsg=4` (`rt=4` for MLP gate/up + lm_head from 4 rows), swept with `QMT_SWEEP=1 q35-bench-qverify` | verify pass 24.3 -> 22.0 ms (3 rows), 29.8 -> 26.9 (4 rows); code 82.9 -> 93.3 |
| `qmv_gate_up_mt`: fused multi-row gate+up+SwiGLU for 2..=4 rows (`Q35_NO_GUMT=1` off) | -0.2..1 ms per verify; code 96.5 |
| GPU `logits_topk` candidates for sampled speculation (`Sampler::dist_cands`, `Q35_CPU_DIST=1` off) | same tokens at a fixed seed; no measurable speed change (the CPU scans were cheap) |
| 4-bit g64 copy of the bf16 MTP head, built at load in 74 ms (`BOZEN_MTP_BF16=1` off) | draft 3.5 -> 2.4, commit 2.3 -> 1.6 ms/round; code 99.1, prose 79.5 |
| prefill GEMM tile height by row count (`bm` 64/128/256) | 62-row prefill 174 -> 98 ms GPU |
| 32..=64 rows -> staged NAX `qverify`; N=48 `in_proj_b/a` -> per-row matvec up to 1024 rows (`Q35_SMALLN_MAX`) | 62-row prefill 98 -> 72 ms; **TTFT 185 -> 75 ms**; **1k prefill 1,082 -> 1,762 tok/s** (oMLX 1,521) |

Gates: `cargo test --release` 9/9 (new: `dist_from_candidates_matches_full_scan`, `sampled_draft_rejection_*`);
`q35-test` 4x PASS, greedy ids identical, layer curve unchanged (L0 4.6e-4 .. L63 3.4e-2); golden prefill 233 -> 469 tok/s.

**Known, pre-existing**: greedy *speculative* output is not token-identical to plain greedy on every prompt (e.g.
"Explain how a hash map works, briefly." diverges at char 34 with the old kernels too): the multi-row verify matvec
uses the algebraic `sc*dot + bi*sum(x)` dequant, plain decode the per-element bf16 dequant (rounding rule 1). Sampled
speculation is exact w.r.t. the verify pass's own (slightly less MLX-faithful) numerics. Open: measure the cost of
per-element dequant in `qmv_mt` / `qmv_gate_up_mt`.

Profiler: `Q35_PROF_T=<rows> FINE=1 bozenai q35-profile <model>` now gives the per-kernel breakdown at any row count
(verify rows and prefill chunks), not only t=1.

Still open vs oMLX: generation (101.8 / 78.7 vs 130.8 / 89.9), 16k prefill (1,652 vs 1,912), long-context decode
(16k: 45.3 plain vs 92.7 — speculation still gated at 16k).

## Step 1 of the beat-oMLX plan (2026-11-29): sampled drafts — done

Plan: (local planning notes, not in the repository).

- **Change** (`arch/qwen35/spec.rs`, `Sampler::residual` in `main.rs`): under sampling each draft is sampled from the
  head's own truncated distribution q (same temp/top-k/top-p), accepted with `min(1, p/q)`, rejections draw
  `max(0, p - q)`. Exact (new unit test `sampled_draft_rejection_reproduces_the_target`, q missing p-tokens and with
  mass outside p). `BOZEN_SPEC_ONEHOT=1` restores the old argmax draft. `BOZEN_TIMING=1` now prints oMLX-style
  per-depth acceptance `[d1=a/b d2=…]`.
- **Measured** (reference workload, reps 1, oMLX stopped): sampled code **82.9** / prose **67.8** tok/s at 2.86
  tok/round vs one-hot 78.5 / 64.8 at 2.68. Conditional per-depth acceptance, sampled: d1 84.6 %, d2 78.8 %, d3 86.2 %.
- **oMLX's real numbers, from its log of the 27B generation run (15:00-15:30)**: 3.11 tok/cycle (not 3.85 — that was
  one request), conditional acceptance d1 82.7 / d2 75.9 / d3 75.6 / d4 77.0 %, ~26.4 ms backbone per cycle, copy
  drafts 110/202. **Our acceptance now matches or beats theirs; the gap is round time** (ours ~35 ms: draft 2-3 +
  verify 28-30 + rollback 0.5 + commit 3, in 3-5 synchronous command buffers) plus their depth 4 and copy drafts.
- Gates: `cargo test --release` 8/8; `q35-test` 4x PASS (greedy ids identical).
- **Also seen**: a 38-token prompt prefills in 173 ms GPU (TTFT 190 ms vs oMLX 141 ms) — `qgemm`'s 256-row tile pads
  short prompts ~7x; fix in plan step 6.
- **Next**: plan step 2 (GPU-resident round: one command buffer per round, deferred GDN commit, fused verify prework).

## Current status (2026-11-29: staged NAX verifier built; phase-5 verify-attention bug found and fixed — see
## "The NAX verifier, measured" and "The verify attention")

**The model runs, matches the reference and is quick.** Correctness: per-layer outputs track the mlx-vlm goldens
(layer 0 ≈ 5e-4 rel_rms, drifting linearly to ~3.5e-2 at layer 63), greedy ids are identical for all four golden prompts,
sampled speculation is distribution-exact, and `generate` / `chat` / `serve` produce coherent text.

Scoreboard, reference workload (temp 1.0 / top_p 0.95 / top_k 20, 400 tokens, same client):

| | code | prose | prefill @16k | decode @16k | 262k |
|---|---|---|---|---|---|
| oMLX (MTP + sampling) | 127.3 | 88.5 | 1,912 | 92.7 | 864 / 39.8 |
| **bozenai** | **80.1** | **62.4** | 1,601 | 44.8 plain² / 47.2 spec @14k | 522 / 13.6 |

(bozenai 80.1 / 62.4 measured 2026-11-29 over 2x(6 code + 4 prose) prompts, 2.62 tok/round, after the multi-row verify
attention; pre-fix 70.2 / 63.3 at 2.27. The oMLX long-context column is the FRESH isolated 2026-11-29 head-to-head
(`bench/results/2026-11-29-qwen38-27b-head-to-head/`): oMLX leads prefill at every context (1.2-1.65x) and decode at
every context (1.5x at 1k with our spec on, 2-3x above 16k where our exact speculation is gated off and their greedy
MTP stays on). The old recorded 16k decode of 77 was that day's shared-server run; isolated today it is 92.7.)

**The 4-bit tensor-core verifier is now built and measured** (`kernels/qwen35/msl/qverify.metal`, the phase-4 "left"
item). It is exact (same rounding family as the prefill GEMM) and beats the matvec **only at the full 5-row verify
round** — where it takes the pass from 36.0 to 32.6 ms (stage-sum) / 38.2 to 35.6 ms (real round). Below 4 rows the
matvec is faster, so it is routed at `t == VERIFY_ROWS` only and the default adaptive-depth workload is unchanged.
**The generation gap to oMLX is no longer the verifier kernel.** Measured decomposition of the remaining 1.6x (127.3/80.1):
1. Both engines' verify passes sit at ~500 GB/s effective against the 12.2 ms weight-read floor (oMLX's 24.9 ms round
   ≈ 514 GB/s; ours 32.6 ms ≈ 400 GB/s + ~10 ms of non-GEMM round latency — per-row attention, conv/recurrent, gates).
   The NAX design family has no more headroom here: the multiply is already on the tensor units, the dequant is one
   unpack per weight, and the wall is per-step issue latency + DRAM latency, not ALU (bisected with `QV_DEFS`).
2. **CORRECTED 2026-11-29 (source-read): oMLX is distribution-exact too.** It *samples* each draft from the MTP head's
   own filtered distribution q (same top-k/top-p/temperature as the target, on a 3-bit coarse `lm_head` + top-64
   rescore) and verifies with standard rejection sampling on the GPU — `accept if u < p/q`, residual `max(p-q,0)`,
   bonus draw on full accept (`~/Downloads/omlx/omlx/patches/mlx_lm_mtp/batch_generator.py:4212-4285`, draft sampler
   `:1944-2025`, q kept as the sampling kernel's `logq`). Its 91.8 % / 3.85 tok/round is the acceptance of a *sampled*
   draft, `1 - TV(p,q)`, against our one-hot argmax draft's `p(argmax)` ≈ 0.6. The earlier "earlier variant accepted
   worse" measurement was taken while the verify-attention bug (rows >= 1 used row 0's queries) was live, so it is void.
   **There is no exactness trade to decide: the gap is our draft distribution, the synchronous round and the verify cost.**

**Where the gap is now — the next levers, in measured order of value:**

1. **Sampled drafts with a proper `min(1, p/q)` test (biggest term, exact)** — as oMLX does (see item 2 above). The
   active plan is (local planning notes, not in the repository)
   (steps 0-6: sampled drafts, GPU-resident round, cheaper 4-bit/3-bit draft head, verify GEMM, long-context decode,
   INT8-activation prefill on by default — user decisions 2026-11-29).
2. **Long-context prefill attention (phase-5 item 2)**: oMLX leads prefill at every context and the gap widens with
   context (1.2x at 16k → 1.65x at 262k, fresh isolated head-to-head). Our `attn_flash` only runs BQ=64; a 128-row
   tile or BKV=128 softmax tile is the fix.
3. **Verify-round GDN latency**: conv + recurrent + gates are latency-bound aux dispatches (~2.5 ms of the 5-row
   round); fusing or batching them across rows is the leftover non-GEMM term.
4. The oMLX *generation* numbers (127.3 / 88.5) are still the 2026-11-29 recorded run, never re-measured isolated;
   re-run `bench/bench_omlx_isolated.sh --reps 2` before chasing them — the 16k decode reference moved 77.5 → 92.7
   when finally measured isolated.

**Validate any change with, in this order** (all must pass): `cargo test --release`;
`BOZEN_NO_CALIB=1 bozenai q35-test <model> oracle/golden/qwen35` (4x PASS, greedy ids identical);
`bozenai qverify-unit` (0 wrong); `bozenai attn-row-test` (0/49152 differ); `bozenai verify-diff <model> <prompt>`
(4/4 rows exact); then `bozenai benchmark --model <model> --reps 2 --ctx ""` for the generation numbers and
`bench/bench_omlx_isolated.sh` for any oMLX comparison. Environment knobs for bisecting:
`Q35_NO_QVERIFY`, `Q35_QVERIFY=bm,bn,bk[,splits]`, `QV_DEFS="#define QV_NOMMA 1"`, `BOZEN_SPEC_DEPTH`,
`BOZEN_NO_SPEC`, `Q35_PROF_T=<rows> bozenai q35-profile` for the per-stage verify cost.

| phase | state |
|---|---|
| 0. oMLX MTP fix + reference numbers + oracle goldens + spec | done |
| 1. `kernels::qwen35` + `arch::qwen35`, plain prefill, per-layer parity | **done** (see below) |
| 2. plain decode + greedy-id parity, first speed number | **done** — greedy ids match, **55.7 tok/s** decode (GPU 17.3 ms/step) after the fusions below; the 150 tok/s target was wrong (2 TB/s), the real plain-decode ceiling on this 1.2 TB/s machine is ~94 tok/s |
| 3. prefill optimisation (tensor units, flash attention, chunk pipelining) | **done (gate partly met)** — prefill **104 → 1,437-1,688 tok/s** (526 at 262k), long-context decode 8.8 → 50 tok/s; the ≥2,000 tok/s at 16k target was not met (see phase 3) |
| 4. MTP speculative decoding (bf16 head, depth 4) | **done; verifier rebuilt 2026-11-29** — sampled speculation exact (greedy/one-hot draft + rejection sampling, unit-tested), adaptive depth 2-3; reference workload **52.8 → 80.1 code / 62.4 prose** tok/s at 2.62 tok/round (was 70.1/64.7 before the two later verify fixes) vs oMLX's recorded 127.3 / 88.5. The old "verifier is ALU-bound at 33 ms" diagnosis is superseded: the NAX kernel exists, and part of the old gap was the verify-attention bug below |
| 5. long context (KV layout, 262k) + final comparison vs oMLX | **done; fresh isolated head-to-head 2026-11-29** — 262,144-token prompt: prefill 522 tok/s / decode 13.6 vs oMLX 864 / 39.8; oMLX leads both phases at every context (see the scoreboard and `bench/results/2026-11-29-qwen38-27b-head-to-head/`) |

### Phase 1 result

```
$ BOZEN_NO_CALIB=1 bozenai q35-test ~/.omlx/models/orcarouter/Qwen3.8-27B-Uncensored-MLX oracle/golden/qwen35
[haiku] 60 prompt tokens
  layer rel_rms: L0 4.9e-4  L15 5.0e-3  L31 9.4e-3  L47 2.1e-2  L63 3.4e-2
  logits rel_rms=7.3e-2; top-5 identical
  greedy: 48/48 identical   prefill 101 tok/s, decode 47.5 tok/s        PASS
[math]  … 34/34 identical, top-5 identical                              PASS
[short] … 33/33 identical, top-5 differs at rank 4                     PASS
[code]  … 48/48 identical, top-5 identical                             PASS
```

The **greedy ids are the gate that matters**: they are exact for all four prompts. The per-layer bound is *not* met
(allowed: < 5e-3 for every layer, then < 1e-3): the residual stream drifts ~5e-4 per layer, linearly to 3.4–4.2e-2 at
layer 63. Reason, after removing every systematic mismatch (see "Rounding rules" below): MLX's quantized matmul and its
`rms_norm` sum in a different fp32 order than our kernels (measured 3e-5 per projection, 9e-5 in the 256-wide q/k norm),
and each bf16 rounding in the chain amplifies those ulps (`ln2` 3e-3 of its own magnitude from `h_mid`'s 7e-4, etc.). Only
a bit-exact copy of MLX's mma/rms_norm reduction trees would go lower; the functional evidence (goldens + coherent text +
exact greedy ids) says the architecture and the rounding model are right.

Debug tooling added (all dev commands):
```
bozenai q35-test  <model> <golden_dir>          per-layer rel_rms, logits, greedy parity, speed
bozenai q35-probe <model> <probe_dir> <out> <layer>   run ONE layer on the probe's input, dump every intermediate
bozenai q35-recur <model> <probe_dir>           recurrence in isolation (bit-exact vs reference: 0.0)
bozenai attn-row-test                          verify attention per-row exactness vs attn_simple, both paths
bozenai verify-diff <model> <prompt>           real-path check: forward_verify rows vs the plain greedy chain
bozenai qverify-unit                            staged NAX kernel vs CPU-computed exact output (aperiodic weights,
                                                varying scales/biases, multi-threadgroup, unaligned wsh, split-K;
                                                envs QV_N/QV_WSH/QV_SPLITS/QVERIFY_BIG/QVERIFY_BM/QVERIFY_BN)
bozenai qverify-probe                           NAX 16x32x16 register-layout ground truth (CT coordinate dump)
bozenai q35-bench-qverify <model> [rows]        qverify vs the multi-row matvec per real shape (SWEEP=1 sweeps tiles,
                                                QV_DEFS="#define QV_NOMMA 1"/QV_NOSTAGE bisect the cost)
oracle/probe_qwen35.py <model> <golden> <prompt> <layer> <out>   the same for stock mlx_vlm (loads one layer's tensors)
oracle/cmp_qwen35.py <probe_dir> <mine_dir>     compare the two dumps
```

## Targets to beat (oMLX, MTP on, warm, isolated)

`bench/results/2026-11-29-qwen38-27b-reference/` (raw run + README with the MTP fix and revert instructions).

Generation, temperature 1.0 / top_p 0.95 / top_k 20, thinking off:

| kind | decode mean | median | min–max | n | ttft |
|---|---|---|---|---|---|
| code | **127.3 tok/s** | 126.4 | 105.0–139.3 | 12 | 141 ms |
| prose | **88.5 tok/s** | 91.1 | 76.0–97.7 | 8 | 139 ms |

Long context — **SUPERSEDED by the fresh isolated 2026-11-29 head-to-head** (`bench/results/2026-11-29-qwen38-27b-head-to-head/`,
same client, only this model served, MTP active, clean audit; the 2026-11-29 numbers below were a shared-server run
whose 16k decode of 77.5 measured 92.7 when isolated):

| ctx | pp code (fresh) | tg code (fresh) | pp code (old) | tg code (old) |
|---|---|---|---|---|
| 1,024 | 1,521 | 93.7 | 1,526 | 106.3 |
| 16,384 | 1,912 | 92.7 | 1,916 | 77.5 |
| 65,536 | 1,553 | 66.2 | 1,551 | 77.4 |
| 262,144 | **864** | **39.8** | 869 | 40.9 |

These numbers **include MTP**, so our engine needs its own speculative loop to be comparable. oMLX's cost structure from
its log: **24.9 ms per 5-row verify round, 3.85 tokens per cycle, 91.8 % draft acceptance, adaptive depth up to 4**;
backbone alone ≈ 6.5 ms per token. oMLX leads prefill at every context and its prefill advantage grows with context;
long-context decode is where its greedy MTP amortisation is strongest.

## Ground truth

`oracle/dump_qwen35_reference.py` (stock `mlx_vlm`, no oMLX patches) writes, per prompt:

```
oracle/golden/qwen35/{haiku,math,short,code}/
  layer_00..63.npy   float32 [T, 5120]   decoder-layer outputs
  final_hidden.npy   float32 [T, 5120]   after the final RMSNorm
  logits_last.npy    float32 [248320]    logits at the last prompt position
  meta.json          prompt text, token ids, greedy ids/text
```

Re-run (needs ~17 GB RAM; stop oMLX first):

```
B=/Applications/oMLX.app/Contents/Resources/Python
PYTHONPATH=$B/framework-mlx-base/lib/python3.11/site-packages $B/cpython-3.11/bin/python3 \
  oracle/dump_qwen35_reference.py ~/.omlx/models/orcarouter/Qwen3.8-27B-Uncensored-MLX oracle/golden/qwen35 --steps 48
```

Prompts are 53–70 tokens, thinking **on** by the model's own template (greedy output starts with `We need …`).

## The math (verified against the reference implementation and against the goldens)

Reference: `mlx_vlm/models/qwen3_5/language.py` — `Qwen3_5Attention` (L943), `Qwen3_5MLP` (L1097),
`Qwen3_5GatedDeltaNet` (L1108), `Qwen3_5DecoderLayer` (L1254), `Qwen3_5Model` (L1295), `LanguageModel` (L1477); MLX's own
Metal kernels ship as headers in `…/mlx/include/mlx/backend/metal/kernels/` (that is where the rounding rules live).

- **Layer**: `h = x + mixer(input_layernorm(x)); out = h + mlp(post_attention_layernorm(h))`. Dense SwiGLU MLP
  (5120 → 17408 → 5120), no MoE, no hyper-connections, no PLE.
- **GDN** (48 of 64 layers; `layer_types[i] == linear_attention`): 16 k-heads / 48 v-heads / head dim 128, conv kernel 4,
  `conv_dim = 2*2048 + 6144 = 10240`, one scalar decay per value head, fp32 recurrent state `[48][128][128]`.
  `g = exp(-exp(A_log) * softplus(a + dt_bias))` (fp32, from bf16 inputs), `beta = bf16(sigmoid(b))`.
  Gated norm uses **silu**, not sigmoid: `out = bf16(bf16(rms(y, w)) * silu(z))` with silu on **fp32** `z`.
- **Attention** (16 of 64 layers; every 4th): `q_proj` = 24 heads × 512, laid out **per head as 256 query ‖ 256 gate**,
  `k_proj`/`v_proj` = 4 heads × 256, plain `q_norm`/`k_norm` RMSNorm over 256, **half-split RoPE** on the first 64 dims
  (pairs `(j, j+32)`, θ = 1e7, `partial_rotary_factor` 0.25 — *the same pairing Flash uses*; the "interleaved" in the
  config only distributes the three MRoPE position axes, which coincide for text), GQA 24 q / 4 kv,
  `scale = 256^-0.5`, output `o_proj(attn · sigmoid(gate))`.
- **MTP head** (phase 4): `mtp.{fc, layers.0.*, norm, pre_fc_norm_hidden, pre_fc_norm_embedding}`, **bf16**,
  `block_size` 3, chained depth up to 4, drafting through the full `lm_head`.
- **Weights**: 4-bit g64 affine everywhere, names `language_model.model.layers.{i}.{linear_attn|self_attn}.*`,
  `language_model.model.{embed_tokens,norm}`, untied `language_model.lm_head`, vocab 248320, 262144 native context.

### Rounding rules (each one cost a measurement; they are what makes parity possible)

1. **Quantized matmul**: MLX dequantizes to the **activation dtype (bf16)** and accumulates the products in fp32:
   `bf16(sc*q + bi)` per element, then the dot in fp32, then round the output once. The algebraically equivalent
   `sc*dot + bi*Σx` form is *wrong* by 1.3e-3 per projection — that alone was half of the original drift.
2. **`mx.fast.rms_norm`** rounds its normalized value to bf16 **before** multiplying by `w`:
   `bf16(bf16(x*r) * w)`, r from the fp32 sum of squares. A python-scalar multiplier is first rounded to bf16
   (`inv_scale` → 0.0883789…), a power of two (e.g. `inv_scale² = 2^-7`) is exact.
3. **bf16 sigmoid is a fused MLX kernel** (`unary_ops.h: struct Sigmoid`): the whole expression runs in bf16 with a sign
   branch — `y = bf16(1 / bf16(1 + bf16(precise::exp(|x|))))`, result `x < 0 ? y : bf16(1 - y)`. Using
   `bf16(1/(1+exp(-x)))` is a 1-ulp error on ~20 % of inputs (it showed up as 1.8e-3 in `beta` and in the conv's SiLU).
4. **bf16 SiLU** = `x * sigmoid(x)` with the same bf16 sigmoid, product rounded once. `_precise_swiglu` (used only by the
   GDN gated norm) is the exception: silu is computed on fp32 `z`, one bf16 rounding of the product.
5. **Attention softmax** runs in log2 space (`scale * log2(e)`, `fast::exp2`), and the P operand of the P·V matmul is
   bf16 while the denominator sum stays fp32 (`steel_attention.h`, `softmax.h`).
6. **RoPE**: `inv_freq[i] = 1/θ^(2i/64)`, angle `pos * inv_freq[i]` in fp32, `cos`/`sin` fp32, pair rotation in fp32, one
   bf16 rounding of the result.
7. **Recurrence**: our kernel is *bit-identical* to the reference's (`q35-recur` reports 0.0): fp32 state, one scalar
   decay per value head, `state*decay`, `kv = Σ state·k`, `delta = (v-kv)*beta`, `state += k·delta`, `y = Σ state·q`,
   simulator-sum reduction order same as theirs.

### Tensor map (what the loader binds)

```
language_model.model.embed_tokens                    # 4-bit, [248320, 5120]
language_model.model.norm
language_model.lm_head                               # untied
language_model.model.layers.{i}.input_layernorm
language_model.model.layers.{i}.post_attention_layernorm
language_model.model.layers.{i}.mlp.{gate,up,down}_proj
# GDN layer (48):        linear_attn.{in_proj_qkv,in_proj_z,in_proj_b,in_proj_a,conv1d,norm,out_proj,A_log,dt_bias}
# attention layer (16):  self_attn.{q_proj,k_proj,v_proj,o_proj,q_norm,k_norm}
```
`linear_attn.norm` is `[128]` (per value-head); `self_attn.q_norm`/`k_norm` are `[256]`; `A_log`/`dt_bias` are bf16.

## Gotchas

1. **Tokenizer differs from Flash**: split pattern `[^\r\n\p{L}\p{N}]?\p{L}+` — **no `\p{M}`**. `tokenizer.rs` now has a
   per-architecture `marks` flag (set from `config::arch`, unit-tested). Chat template is the same hand-written one
   (`chat_prompt` reproduces the 27B template byte for byte for these prompts, checked by `tok-test`).
2. **KV is 2.6× Flash's**: 16 layers × 4 kv heads × 256 dims × (k+v) × 2 B = **65 KB per token** → 17 GB at 262k.
   Phase 1/2 allocate `cap = --ctx`; long-context layout is phase 5.
3. **`mtp.*` tensors are root-level in *both* checkpoints** (the 27B's patched shard and Flash's). `open_model`'s store
   filter must skip them **only** for `qwen3_5` — a blanket `!n.starts_with("mtp.")` broke Flash's MTP head
   (`mtp.fc_embedding.scales not in aux arena`). It is arch-scoped now.
4. **`--no-calib` / 4-bit sidecars are Flash-only.** `apply_requant_env` early-returns for non-`qwen4_exp` and
   `ensure_calibration` is Flash-only; the 27B never touches them.
5. **Benchmark hygiene**: `omlx start` serves every model under `~/.omlx/models`; another client asked for Flash-Next
   (141 GB) mid-run twice and poisoned the numbers. Always use `bench/bench_omlx_isolated.sh <model>`.
6. **`bench/regress/base_flash` predates the automatic calibration**: a Flash run today calibrates and builds the
   activation-weighted sidecars (`experts4_0-47_aw_v1.bin`, `dense4_*`), so it can no longer be byte-compared with that
   baseline. Verified instead that Flash still runs and that its code path is untouched by this work (the only shared
   edits are the arch-scoped store filter, `require_qwen` and the tokenizer flag; a `--no-calib` run of the 200-token
   code prompt produces the familiar output). Re-capture the baseline before the next Flash restructure.
7. **`bozenai models` now lists two runnable models** (`qwen4_exp` Flash and `qwen3_5` 27B), so `chat`/`serve`/`benchmark`
   without `--model` ask which one — set `model = "…"` in the config to restore a default.

## Plan

### Phase 2 — what the decode step actually costs (measured, 2026-11-29)

Machine: M5 Ultra, **~1.2 TB/s** peak read (the `bench-bw` probe only reaches 675 GB/s — do not trust it; the tuned `qmv`
hits 1.17 TB/s, which is the honest number). One decode step must stream every weight: 48 GDN layers × 191.7 MB +
16 attention layers × 186.2 MB + lm_head 636 MB = **12.8 GB**, i.e. **10.7 ms → 94 tok/s** is the floor for plain decode.
The "≈150 tok/s at batch 1" target in the earlier version of this file would have needed 2 TB/s; oMLX's 127 tok/s is
*amortised over 3.85 speculated tokens per weight pass*, nothing else.

Measured step breakdown (`bozenai q35-profile`, FINE=1 gives the per-stage table; GPU ms per step):

| stage | ms/step | share | note |
|---|---|---|---|
| GDN MLP (48 layers) | 7.41 | 42.9 % | gate_up 96 µs + down 51 µs per layer = 890 GB/s |
| GDN mixer (48 layers) | 5.05 | 29.2 % | qkv 31 / z 21 / out 21 / gates,conv,qk,recur,norm ~27 µs per layer |
| attention MLP (16) | 2.43 | 14.0 % | same shape as GDN's |
| attention mixer (16) | 1.71 | 9.9 % | q 36 / k,v 8 / prep 25 / attn 8 / o 20 µs per layer |
| norm + lm_head + argmax | 0.69 | 4.0 % | lm_head 636 MB at 1.04 TB/s = at peak |
| **total** | **17.29** | | 57.8 tok/s GPU-side, 55.7 end to end |

Matmuls stream at 890-1050 GB/s in context (74-88 % of peak) and 1.0-1.17 TB/s when isolated; the ~2.5 ms that is not
matmul is latency-bound aux kernels (`attn_prep` 25 µs, `recurrent` 8 µs, `norm` 7 µs, `conv`/`gates`/`qk_norm`/`norm_gate`
3-4 µs each per layer).

Done in this phase (47.5 → 55.7 tok/s, layer-0 parity improved 4.9e-4 → 2.7e-4 on the way):

1. **`qmv` geometry tuned per shape** (`q35-bench-qmv`, `SWEEP=1`): with K ≥ 5120 everywhere, `rt=1, nsg=4` for wide
   matrices and `rt=2, nsg=8` for the 48-row gate projections; +1.4 % end to end, but the sweep is what established that
   the matmuls were not the problem.
2. **`rmsnorm_add`** — residual add folded into the following norm: −2 dispatches/layer. The bigger win was inside it:
   the norm ran as ONE 256-thread threadgroup over 5120 elements (20 serial elements per thread, one core busy) and cost
   **19.4 µs**; 1024 threads → **7.2 µs** (−0.9 ms/step).
3. **`qmv_gate_up`** — gate+up+SwiGLU in one dispatch (the copied Flash kernel needed two parity fixes: per-element bf16
   dequant, and MLX's bf16 sigmoid). SwiGLU error 3.9e-3 → 1.7e-3, mlp_out 2.5e-3 → 1.3e-3.
4. **`qmv2`** — two same-shaped projections in one dispatch: GDN `in_proj_b`+`in_proj_a`, attention `k`+`v` (−0.14 ms).
5. **Pipelined greedy decode** — `Model::decode_enqueue` encodes 2 steps per command buffer with a GPU-side token ring in
   `sc.ids` (8 slots); output is byte-identical to the per-token loop, +1 % (the CPU stall was smaller than the profile
   suggested). Sampled decode still round-trips the 497 KB logits (negligible, 55.6 tok/s).

Outcome of the three items this phase listed (all revisited later, none adopted):

1. **Level-merged dispatch** — not needed: the profile puts dispatches at 0.7 ms of a 17.3 ms step, and phase 3/4 showed
   the wall is the matmul/conv arithmetic, not barrier drains.
2. **GPU-side sampling** — not needed either: sampling moved to the CPU over the same `Sampler::dist` the plain path uses
   (that is what makes sampled speculation exact) and the extra full-vocabulary scans cost ~1-2 ms per round.
3. **Faster aux kernels** — `attn_prep`/`recurrent` never became the bottleneck (0.3 ms/step combined in the phase-4
   round profile); the long-context attention was the real one and is handled in phase 5.

### Phase 3 — what was done and what it now costs (measured 2026-11-29)

Prefill was reading all 12.8 GB of weights **once per token** (`qmv` with m = t). Three things fixed it:

1. **`qgemm` on the tensor units** (copied from `qwen4_exp`, own copy in `kernels/qwen35/msl/qgemm.metal`) with a
   `linear()` helper in `arch/qwen35/mod.rs` that picks GEMM from 32 rows up (below that the matvec wins) and keeps the
   fused matvec paths (`qmv_gate_up`, `qmv2`) for decode. Tile swept with `Q35_GEMM=bm,bn,bk,sg` on a 6k-token prompt:
   `256x64x256`/8 simdgroups = 3.51 s; `bn=128` is 2.3x slower (the `[BN][BK]` bf16 staging tile hits the 32 KB
   threadgroup limit), `bk=128` +5 %, `sg=4` +2.3x. Activation rows are padded to 128 (`PAD`) so a tile never reads past a
   buffer.
2. **`attn_flash`** — causal flash attention on the tensor units (matmul2d QK^T, online softmax in log2 space with
   `fast::exp2`, bf16 P, fp32 O accumulator), one threadgroup per 64 query rows x q head, GQA 24:4.
3. **`attn_decode`** — split-K decode attention: pass A walks 128-key chunks with 8 simdgroups (one K/V row read serves all
   6 q heads of the kv head), pass B merges the chunk partials. This is what fixed decode at long context.

| ctx | prefill (ours) | decode (ours) | oMLX prefill | oMLX decode (MTP) |
|---|---|---|---|---|
| 2,352 | **1,628 tok/s** | 56.5 | 1,526 (at 1k) | 106 |
| 9,052 | 1,637 | 52.7 | ~1,900 | ~80 |
| 14,159 | 1,548 | 49.8 | 1,916 (at 16k) | 77 |
| 32,052 | 1,264 | 44.3 | 1,551 (at 65k) | 70 |

**Gate status:** oMLX is beaten at 1-2k and roughly matched at 9k; at 16k we are 19 % behind (1,548 vs 1,916), and 2,000
tok/s is not reached. `≥900 at 262k` is untested (extrapolating the 32k point, ~455 tok/s — the O(L) attention term is
then twice the matmul FLOPs).

### Why the prefill stops at ~1,550 tok/s (measured, not guessed)

A 6k-token prefill with the tuned tile is 3.51 s = 0.58 ms/token = 54 GFLOP/token → **93 TFLOP/s effective**. Bisecting
the GEMM kernel with `Q35_GEMM_DEFS`:

| variant | prefill (6k tokens) | so |
|---|---|---|
| normal | 3,510 ms | |
| `#define NODEQ` (no dequantize) | 3,214 ms | dequantize = **8 %** |
| `#define NOMMA` (no tensor-unit matmul) | 731 ms | the matmul = **79 %**, everything else (attention, norms, GDN, dispatch) = 21 % |

So it is neither weight bandwidth (8 %) nor dispatches: the tensor-unit MMA itself is the wall at ~118 TFLOP/s for the
matmul part. The tile is capped by the 32 KB threadgroup memory (`BN*BK*2` bytes), so a bigger tile is not available to
this kernel structure — the next step is a real multi-stage pipeline (double-buffered `sB` with `bk=128`, async copies),
worth an estimated 15-30 %, i.e. exactly the gap to 1,900-2,000 tok/s. Phase 3's other two items turned out to be
non-items: the embedding is already a GPU gather (no CPU work to overlap with the GPU), and level-merged dispatch only
buys the 21 % non-matmul slice, which is dominated by the O(L) attention at long context, not by dispatch latency.

Prefill chunking is unchanged (`engine.prefill_chunk`, 4096 rows per pass; every GEMM sees one chunk).

### The NAX verifier, measured (2026-11-29)

`kernels/qwen35/msl/qverify.metal` implements MLX's `qmm_t_nax_staged_impl` design for our affine int4-g64 layout:

- the multiply runs on the M5 NAX units as 16×32×16 `mpp::tensor_ops::matmul2d` register-fragment ops (the exact
  operand layout of MLX's `BaseNAXFrag`, **verified against the cooperative tensors' own `get_multidimensional_index`
  by `bozenai qverify-probe`** — the SDK headers leave the mapping opaque);
- the SIMT lanes unpack each weight ONCE (`bf16(sc*q + bi)`, bit-identical to MLX's staged loader — `(s/16)*(16q)` = `fl(s*q)`),
  into a double-buffered threadgroup tile, one BK step ahead in registers (the prefetch that hides DRAM latency);
- **split-K** (grid z, fp32 partials + `qverify_combine`) multiplies the threadgroup count for narrow N and caps the
  serial K-steps per threadgroup — both were walls: ~640 tg in flight and ≤ ~64-68 steps/tg (one step is ~350 ns of
  issue+latency, so 272 unsplit steps alone cap a GEMM at ~350 GB/s);
- routed in `linear()` at `t >= VERIFY_ROWS` (gdn/attn/mlp/lm_head of the verify pass). `Q35_NO_QVERIFY=1` falls back to
  the matvec, `Q35_QVERIFY=bm,bn,bk[,splits]` sweeps.

Numbers (5-row verify pass, stage-sum profile / real spec round):

| rows | qverify | qmv_mt | so |
|---|---|---|---|
| 2 | 30.7 ms | 20.4 | matvec wins by 10 ms |
| 3 | 31.2 | 25.1 | matvec wins |
| 4 | 31.9 | ~30.9 | par |
| 5 | 32.6 | 36.0 | **qverify wins 3.4 ms** (real round 35.6 vs 38.2) |

The staged kernel's cost is flat in t (tensor units do the multiply); the matvec scales with t. Hence the routing —
and hence also the honest conclusion: at the default adaptive depth (2-3) the kernel is dormant, the workload numbers
are unchanged (70.2 / 63.3 vs the recorded 70.1 / 64.7), and forcing depth 4 does NOT pay (the extra draft+commit ms
eat the verify saving, and the chained MTP drafts visibly degrade — measured with both verify kernels).

Why it does not reach oMLX's 24.9 ms: bisected with `QV_DEFS` (NOMMA = skip the mma, NOSTAGE = skip the unpack):
staging+fetch alone is 1.4 ms of a 13 ms GDN-MLP stage, the mma+barrier phase 6.5, both together 13 — per-step issue
latency serialises with the unpack, and both engines land at the same ~500 GB/s effective. Further measured dead ends
(see Risks): deeper register-ring prefetch (4-12 steps) is *slower* than depth-2 (occupancy), the qgemm-style slice-op
mma is 60 % slower at these tile sizes (per-issue overhead dominates tiny tiles), splits saturate at 4-8.

**Correctness gates** (all pass): `bozenai qverify-unit` — synthetic aperiodic 4-bit weights with varying per-group
scales/biases, multiple threadgroups, unaligned `wsh`, split-K variants, CPU-computed expected output (the FIRST version
of this test had period-16 weights and could not see step-permutation bugs — the Ws-parity bug it later caught is the
reason the test is aperiodic now); `qverify-probe` — NAX register-layout ground truth; `q35-test` — all four goldens
still PASS (greedy ids identical, layer drift unchanged); greedy output at default depth is token-identical with the
kernel on and off. rel_rms vs the matvec is ~3e-3 (different fp32 reduction order, same family as the prefill GEMM).

### The verify attention: a real bug found, fixed, and made faster (2026-11-29)

While building phase-5 item 1 (the multi-row verify attention), `bozenai verify-diff` (new dev command: prefill two
states, feed state A's true greedy chain as the verify rows of state B, compare per-row argmaxes) exposed a latent
phase-5 bug: **the per-row verify loop never offset its q view per row, so verify rows >= 1 silently attended with
row 0's queries** (`attn_decode`'s QS head-stride indexes `q[h*QS*HD]` — the row term was meant to come from the
caller's view offset and never did). Argmax robustness masked it — the greedy gates and every benchmark since phase 5
passed — but each verify round's rows >= 1 computed wrong logits, which perturbed the sampled acceptance
distribution and cost tok/round. Found by kernel-level instrumentation (a QVD dump of the q value actually read:
identical for rows 1-3), reproduced synthetically in `bozenai attn-row-test` (rows 1-3 fully wrong vs `attn_simple`).

The fix is the phase-5 item itself: a new `attn_rows_partial/combine` pair (one threadgroup per 128-key chunk per kv
head; **simdgroup r computes query row r over the whole chunk**, reading its q from the head-major layout with the row
term in-kernel) — one dispatch pair per attention layer instead of R, **every K/V line read once per round instead of
R times**. Routing in `attn.rs`: `attn_decode_rows` for 2..=8 rows up to the partial buffer's 32k chunk budget;
the per-row fallback now passes the row-offset view (correct for >16k). The single-row decode path (t=1) is
unchanged and was always correct.

Measured (5-row verify pass, stage-sum): attn mixer 5.07 -> 3.71 ms; total 32.6 -> 31.1 (qverify on) / 34.8 (off).
End to end (reference workload): **code 70.2 -> 80.1 tok/s** (2.27 -> 2.62 tok/round — the corrected logits accept
better); prose unchanged within noise. Long context re-measured with the KV-once round: spec +2 % vs plain at 14k
(47.2 vs 46.2), still -10 % at 32k (35.1 vs 39.3) — **the 16k spec gate stays** (phase-5 item 1's "opens to 32k"
hope did not survive measurement). Correctness gates: `attn-row-test` 0/49152 elements differ vs `attn_simple` on
both paths; `verify-diff` 4/4 rows exact; all four goldens PASS; greedy spec output token-identical to plain greedy.

### Phase 4 — MTP speculative decoding (done, target missed)

> Historical record of the phase as run on 2026-11-29. Both "why it is 70 not 127" numbers below are superseded:
> the NAX verifier now exists (see "The NAX verifier, measured"), and part of the acceptance shortfall was the
> verify-attention bug (see "The verify attention"). Current scoreboard: **80.1 code / 62.4 prose at 2.62 tok/round**.

State: **exact and working, 1.8x short of oMLX.** Greedy verification is byte-identical to plain greedy decoding on every
prompt tried; sampled verification is distribution-exact (greedy/one-hot draft + rejection sampling, unit-tested).

Reference workload (temp 1.0 / top_p 0.95 / top_k 20, 400 tokens, same client as the oMLX reference run):

| | code | prose | tokens/round |
|---|---|---|---|
| oMLX (MTP + sampling, recorded 2026-11-29) | 127.3 | 88.5 | 3.85 |
| bozenai, sampled speculation (2026-11-29, before the verify fixes) | 70.1 | 64.7 | 2.28 |
| **bozenai, sampled speculation (2026-11-29, after the verify fixes; current)** | **80.1** | **62.4** | 2.62 |
| bozenai, no speculation | 52.8 | 52.9 | 1.00 |
| bozenai, greedy + speculation | 67-81 | — | 2.6-3.3 |

**How it works** (`arch/qwen35/{mtp,spec}.rs`, `kernels/qwen35` additions):

1. The head is one **full-attention** decoder layer plus input fusion, all bf16 (`mtp.*` tensors, ~850 MB): `fc` takes
   `cat(norm(embedding), norm(hidden))` — `gemv_bf16` and `concat2` were added for that.
2. A draft row pairs *(hidden at position p, token at p+1)* and predicts *p+2*, so the head chains on its own output:
   the seed is the argmax of the last row, each further draft is one single-row MTP pass (`Mtp::step`).
3. The prompt seeds the head from the last 64 positions (`MTP_PREFILL`), positions offset so the RoPE matches the
   backbone. **Shortcut:** a sliding window over the prompt — draft quality only, verification is exact.
4. A round: `cur_depth` drafts → one target pass over `cur_depth+1` rows (`forward_verify`, per-row greedy) → accept the
   longest prefix → roll the GDN state back from per-row snapshots (`gdn_conv`/`gdn_recurrent` grew an `nmid` path;
   ≤4 rows x 3.1 MB fp32 per layer) and set `kv.len` back → one MTP pass over the accepted rows also yields the next seed.
5. **Sampled mode** (`temp > 0`): the draft stays the head's argmax, i.e. `q` is one-hot, so the acceptance test is
   `u <= p(draft)` and a rejection draws `p` without that token — exact, and no CPU work. Earlier I sampled the drafts
   from the head's truncated distribution with a general `min(1, p/q)` test: same exactness, but it accepted *worse*
   (0.67 vs 0.8 per position) and cost a full-vocabulary scan per draft.
6. **Adaptive depth** (qwen4_exp's rule): `ema += ((a >= 2) - ema)/12`, start at 3 and close to 2 when it stops paying.
   Depth sweep (greedy, one prompt): 2 → 71.1 tok/s, 3 → 69.5, 4 → 62.0 — the chained drafts degrade faster than an
   extra verify row costs, so 4 is a loss.

**Why it is 70 not 127 tok/s — two measured numbers.**

1. **The verifier costs 33 ms against a 12.2 ms weight-read floor.** A round is verify 33 + drafts 4 + rollback 0.5 +
   commit 2.8 ms = ~41 ms for 2.3-2.8 tokens. The pass is *ALU*-bound: one row reads 12.8 GB in 17.7 ms (723 GB/s) but
   four rows cost 1.9x, because the 4-bit dequant + multiply per weight runs in the SIMT lanes. Every tensor-unit
   alternative **measured worse**: a short-tile GEMM swept over bm 8-32 x bn 8-32 x bk 128-256 is 74-83 ms —
   `matmul2d` needs the dequantized weights staged in threadgroup memory, and that staging traffic (not the grid width)
   dominates. Reverted, with the reason in `linear()`.
2. **Exact sampling costs ~1.5 tokens per round.** Our acceptance is `p(draft)` ≈ 0.6/position → 2.28-2.7 tokens/round.
   ~~oMLX's 91.8 % is the argmax match rate~~ — **wrong** (corrected 2026-11-29): oMLX samples its drafts from q and
   rejection-samples exactly; see "Current status" item 2.

A third attempt also went backwards and is recorded so it is not retried: splitting the dot product into four
accumulators to break the FMA dependency chain cost **22 %** (register pressure with `MT=4`), reverted.

**Left for phase 4 — one change:**

- ~~**A 4-bit tensor-core matmul that consumes the packed weights directly**~~ — **built and measured, 2026-11-29**
  (see "The NAX verifier, measured" below). Outcome: exact, ~10 % faster than the matvec at the full 5-row round,
  slower below 4 rows, routed accordingly. It does not close the generation gap; the remaining terms are the
  verify round's non-GEMM latency and oMLX's greedy-verify acceptance policy.
- Optional, if the NAX path is out of reach: scenario-match oMLX by verifying greedily under sampling (accept the draft
  when it equals the target's argmax). That reaches their 3.85 tokens/round but is **not** distribution-exact; today we
  keep exactness.

### Phase 5 — long context and the head-to-head (measured 2026-11-29)

Full tables live in `bench/results/2026-11-29-bozenai-qwen38-27b/README.md`; the short version:

| ctx | prefill ours | oMLX | decode ours | oMLX |
|---|---|---|---|---|
| 2,352 | **1,484** | 1,526 (1k) | 55.3 (spec) | 106 |
| 14,159 | 1,627 | 1,916 (16k) | 51.8 (spec) | 77 |
| 64,052 | 1,646 | 1,551 (65k) | 34.8 (plain) | 70 |
| 259,052 | **526** | 869 (262k) | 17.9 (plain) | 40.9 |

Generation with the reference workload (temp 1.0 / top_k 20, 400 tokens): **70.1 tok/s code, 64.7 prose, 191 ms TTFT**
against oMLX's 127.3 / 88.5 — that remaining gap is the verifier, not the loop (see phase 4).

Done in this phase:

1. **262k works.** 259k-token prompt: 492 s prefill, 17 GB of KV (65 KB/token, the layout is one flat
   `[NKV][cap][HD]` buffer per attention layer — no paging needed at this size), decode 17.9 tok/s.
2. **The per-row verify attention was the long-context blocker** (spec decoding fell to 4.5 tok/s at 64k): the verify
   path ran the chunked split-K decode kernel once per row (`attn_decode` gained a `QS` head-stride so it can pick
   row r out of the head-major q). 6k: 35 → 63 tok/s, 14k: 21 → 52, 32k: 8.8 → 31.7. **This change carried the
   row-offset bug**: the QS stride indexes `q[h*QS*HD]` and the row term was meant to come from the caller's view
   offset, which was never passed — rows ≥ 1 attended with row 0's queries until the later verify-attention fix
   (see "The verify attention"). The speed numbers above were measured with the bug present; the corrected path
   is faster still (one dispatch pair per layer).
3. **`attn_flash` tile swept and a correctness trap found**: `BQ` must stay 64 — with BQ ∈ {8,16,32} the kernel produces
   wrong output (layer 15 rel_rms 0.14 instead of 5.2e-3) because the matmul2d destination layout is only valid for the
   full 64-row tile. SG=8 instead of 4 is free speed (+14 % prefill). The default is now `(64, 64, 8)` and the sweep knob
   is `Q35_FLASH=bq,bkv,sg`.
4. **Speculation is gated by context**: `spec_ctx = ids.len() + max_tokens <= 16384`. Measured: tied at 14k, a loss from
   32k (a verify round pays R KV reads; plain decoding pays one).

Left in phase 5:

1. ~~**A verify-round attention that reads the KV once for all R rows**~~ — **done 2026-11-29** (`attn_rows_*`,
   see "The verify attention"): one dispatch pair per layer, KV read once per round, and it fixed the phase-5
   row-0 query bug. Re-measured: the 16k spec gate stays (32k is still a 10 % loss).
2. **A faster flash prefill attention for ≥128k** (currently BQ=64 only, ~1,437 tok/s at 32k, 526 at 262k vs oMLX 869).
   Needs a correct 128-row tile (two destination fragments) or a BKV=128 variant with a smaller softmax tile.
3. **Prefix cache** (generalise `prefix.rs` to GDN conv + recurrent state + KV) — not started; nothing in the numbers
   above depends on it, it only matters for repeated system prompts in `serve`.
4. ~~Sampled speculation~~ done (phase 4); ~~what remains for generation speed is phase 4's 4-bit MMA verifier~~ —
   also done (2026-11-29). What remains for generation speed is the acceptance-policy decision and the GDN round
   latency (see "Current status").

## Risks / measure first

- ~~**The only route to oMLX's numbers is the 4-bit MMA verifier**~~ — built and measured (2026-11-29): it wins only
  ~10 % at the full 5-row round and is dormant at default depth. **Treat further verifier-kernel tuning as wasted**: the
  multiply is on the tensor units, the dequant is one unpack per weight, and both engines sit at ~500 GB/s effective
  against the 12.2 ms floor. The generation gap decomposes into (a) the acceptance policy below (dominant),
  (b) the GDN conv/recurrent/gates round latency, and the long-context gap into oMLX's prefill attention tile.
- ~~**Exactness was a deliberate trade**~~ — **wrong, corrected 2026-11-29**: oMLX verifies with exact rejection
  sampling over *sampled* drafts (see "Current status" item 2). The acceptance gap is our one-hot draft, not a policy.
- **Trust exactness claims only where they are tested end to end**: the phase-5 verify-attention bug survived every
  gate (goldens, benchmarks, a 150-token greedy A/B) because argmaxes are robust to a wrong-but-plausible mixer
  output; only a per-row diff against the plain chain (`verify-diff`) exposed it. When touching the verify path, run
  `verify-diff` and `attn-row-test`, not just the goldens.
- **Measured dead ends, do not retry**: short/narrow-tile GEMM for verify rows (74-83 ms vs 33), 4-way accumulator split
  in `qmv_mt` (+22 %, register pressure), `attn_flash` with `BQ < 64` (wrong results), `qgemm` with `bn=128` (2.3x
  slower), `bench-bw` as a bandwidth reference (reports 675 GB/s where the real peak is ~1.2 TB/s), qverify with a
  register-ring prefetch deeper than 2 steps (PF 4-12: slower, occupancy), qverify with the qgemm slice-op mma (60 %
  slower at verify tile sizes), qverify splits beyond 4-8 (saturate), qverify below 4 rows (the matvec wins by up to 10 ms).
- **The oMLX generation column is the recorded 2026-11-29 run**; the long-context columns were RE-MEASURED isolated
  on 2026-11-29 (`bench/results/2026-11-29-qwen38-27b-head-to-head/`, clean audit). Always use
  `bench/bench_omlx_isolated.sh` for oMLX numbers.
- **`Arch::Qwen35` is a shipped decision**: `config::classify` (with the `text_config` shape gate), `implemented()`,
  `engine::load`, `bozenai models` and the docs all change together; a mismatched `qwen3_5` shape is refused
  (`config::tests::detect`).
- **The per-layer golden bound (5e-3) is not reachable** without replicating MLX's fp32 reduction order in the matmul and
  rms_norm; do not spend more time on it. Judge phase-1 regressions by the greedy ids and by the per-layer curve shape
  (layer 0 ≈ 5e-4, layer 63 ≈ 3–4e-2).

## GGUF loading (2026-11-30)

`bozenai convert <file.gguf>` / `--model <file.gguf>`: a llama.cpp GGUF of `qwen35` (Qwen3.8-27B) or `qwen4exp`
(Qwen3.8-Flash-Next) is converted ONCE into a native MLX-format directory in `~/.cache/bozenai/gguf/<name>-<hash>`
(config.json written last = complete marker), then every existing code path runs unchanged.
- `crates/weights/src/gguf.rs` (container, split sets, refuses fork-only types 40-43/63-66 and prism.hadamard),
  `gguf_dequant.rs` (24 GGML types; bit-identical to gguf-py's reference: `cargo test -p weights`, golden data from
  `oracle/gguf_dequant_ref.py`), `gguf_grids.rs` (ggml tables, MIT), `mlx_quant.rs` (encoder), `st_write.rs`.
- Encoder: per group the best (squared error, bf16-rounded scale/bias) of MLX's rule, min/max both directions, and a
  detected grid (step from the span / whole steps, tolerance 0.3 step, least-squares refit, bias at either edge with
  the detected step count). The grid candidate makes re-encoding an already-quantized model near-lossless.
- Per-arch mapping `arch/qwen35/gguf.rs`, `arch/qwen4_exp/gguf.rs` invert llama.cpp's converter: renames, un-merging
  (attn_qkv_gate, ssm_beta_alpha, hc_*_down_inject, ffn_gate_up_exps, indexer q/k, MTP eh_proj by columns), V-head
  un-reorder, A_log = ln(-ssm_a), conv1d layout. Norms: 27B checkpoint stores (1+w) like GGUF -> unchanged; Flash kernels
  add 1 themselves -> GGUF norms - 1 (except linear_attn.norm, unshifted everywhere). NB: llama.cpp's own
  `mtp.pre_fc_norm_*` follow the same (1+w) rule (an earlier "fix" assuming otherwise was wrong, reverted).
- Flash with no MTP head in the checkpoint: `FlashMode::NoMtp` (plain decode with per-request sampling).
- Verification:
  - 27B, F16 GGUF made by llama.cpp's converter from our MLX checkpoint (`oracle/mlx_to_hf_qwen35.py` -> HF bf16 ->
    `convert_hf_to_gguf.py`): `gguf-diff` worst quantized rel_rms 8.7e-4, norms/conv/A_log/dt_bias exact; goldens 4/4
    PASS (48/48, 34/34, 33/33, 48/48 identical), verify-diff 4/4. Conversion 15 s (54.6 GB -> 16 GB).
  - 27B lossy GGUFs via llama-quantize (from the same 4-bit-derived F16, so two quantizations stacked; reference = our
    4-bit model): Q8_0 29.0 GB logit rel_rms 0.097, greedy 163/163; Q6_K 22.4 GB 0.374, 132/163; Q5_K_M 19.6 GB 0.443,
    94/163; Q4_K_M 17.0 GB 0.452, 98/163; IQ4_NL 16.3 GB 0.599, 101/163; Q4_0 15.7 GB 0.611, 106/163; IQ4_XS 15.7 GB
    0.612, 90/163; Q3_K_M 13.7 GB 0.852, 25/163. Q4_K_M chat output is clean (148.7 tok/s).
  - Speed of a converted Q8_0: code 144.2 / prose 93.9 tok/s, prefill 1k 2,122 / 16k 1,971 tok/s = native.
  - Flash Next: 4-layer + MTP subset (`oracle/flash_subset_for_gguf.py`, f16 intermediate; bf16 hides 6/8-bit grids)
    -> llama.cpp GGUF -> `bozenai convert` -> `gguf-diff` vs the original oQ6e tensors: all 271 tensors match, 206 under
    1e-3, worst 4.7e-3 (the 8-bit ones: f16 noise vs a 1/255 step); norms exact. No full Flash GGUF tested end to end.
  - No regressions: cargo test 16/16, native 27B goldens 4/4; Flash `bench/regress` output of the pre-GGUF commit
    (034a169) and of this build are byte-identical. The stored baselines were stale (Flash calibration + sidecars were
    rebuilt on 2026-11-30 12:36) and were refreshed.
- Dev: `bozenai gguf-diff <a_dir> <b_dir> [filter]` (VERBOSE=1 lists every tensor), `BOZEN_GGUF_QBITS=8` (27B: write
  8-bit to separate GGUF error from re-quantization error).
