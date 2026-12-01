# WORK: serve dashboard + multi-user concurrency

> Live state of this work. Update after every step. Plan (approved 2026-11-30): phases A (server + dashboard) →
> B (Flash-Next `--concurrency`) → C (27B) ; vision and Inkling2 are tracked in WORK-VISION.md / docs/inkling2.md.
> Rules: single-user kernels stay bit-identical; batched kernels live in their own `*_batch` kernel sets;
> oMLX numbers only from `bench/bench_omlx_isolated.sh` with `OMLX_RESTART=1` (shared oMLX restarted afterwards).
> Concurrency target: 2-8 sequences, benchmark 1/2/4/8 clients vs oMLX `max_concurrent_requests = 8`.

## Current status (2026-11-30)

**Phase A done.** `serve` moved to `crates/bozenai-cli/src/server/`:
- `mod.rs`: acceptor thread → one handler thread per connection → `Job` channel → engine thread (owns the Metal
  engine, FIFO). Queued requests wait in the channel (not the TCP backlog); body cap 64 MB.
- `metrics.rs`: process-wide stats (totals, recent p50/p95 TTFT / decode / prefill / tok-per-round, active + queued
  sequences, 10-min 1 Hz series, last 50 requests, prefix-cache usage via `prefix::usage()`, memory via sysctl).
  Prefix-cache reuse per request comes from `engine::LAST_CACHED` (set in qwen4_exp `decode.rs`).
- `dashboard.html` (include_str!, no CDN): tiles, 3 live charts with crosshair tooltips, active/recent tables,
  light/dark (OS default, toggle, `?theme=`), `?once` = single snapshot (headless screenshots).
- Endpoints: `/` `/dashboard` `/metrics` `/metrics/stream` + the OpenAI ones.
- Verified (27B): 3 concurrent streamed requests queue and complete; greedy server answer byte-identical to
  `chat --temp 0`; screenshots in both themes look right.

**Phase B (Flash-Next) first version done — beats oMLX at 1/2/4/8 clients** (bench/results/2026-11-30-flash-concurrency.md):
aggregate 172/185/248/282 vs oMLX 148/177/207/226 tok/s.
- Kernel sets: `kernels::qwen4_exp::Kernels` carries a `Srcs` table; `Kernels::new_batch` uses `qwen4_exp_batch/msl/*`
  (pipeline namespace `qwen4_exp_b`). Batch-only kernels: `qmm_tgp.metal` (tile GEMM from qwen35, extended to 6/8-bit + g128)
  routed for 9..64-row qmv with N >= 4096; `qmv_wide` (scalar wide matvec, opt-in BATCH_QMV_WIDE, ALU-bound, not used);
  8-row `qmv_mt` chunks otherwise. `linear()` threshold for the batch set: BATCH_GEMM_MIN (default 33 = never; qgemm slower).
- `arch/qwen4_exp/batch.rs`: `Slot` (SeqState + MTP KV + SpecCtrl + per-request sampling), `BatchScratch`, `batch_round`
  (shared stages over T = B*R rows; per-sequence GDN conv/recurrence/commit, attention, PLE conv, decide/rollback, MTP
  attention side by side). HC/MoE always on the fused matvec paths (BATCH_HC_FUSED_MAX default 32).
- `arch/qwen4_exp/batch_host.rs`: admission (prefill into a slot on the batch kernels, prefix cache lookup/insert, MTP KV
  swapped into one shared MtpState), pipelined rounds (3 cbs x 2 rounds), drain on membership change, adaptive depth 2/3.
- Engine trait: `enable_concurrency / batch_admit / batch_step / batch_has_free / batch_active`; server `batch_loop`.
- Gates: bench/regress diff IDENTICAL (single-user path untouched); 2 concurrent greedy = solo for the first slot; 8
  concurrent greedy answers coherent.
- Dev: `batch-bench --model M --b 1,4,8 [--tokens N] [--temp T]`, `bench-qmv-wide`, BATCH_SKIP=moe,hc,gdn,attn,lm,mtp,rollback,
  BOZEN_TIMING=1 prints per-cb `[batch B=.. depth ..: ms GPU/round, tok/round/seq]`.

**Phase C (27B) done — beats oMLX at 1/2/4/8 clients** (bench/results/2026-11-30-27b-concurrency.md): 108/168/229/273 vs
oMLX 100/135/200/251 tok/s, TTFT 2-3x lower.
- `kernels::qwen35::Kernels` got the same `Srcs` split (`qwen35_batch/msl`, namespace `qwen35_b`), `share_packed` (the batch
  set reuses the single-user packed int4 verify copies), `attn_gqa_partial_only` + `attn_rows_combine`.
- `linear()` (qwen35): batch set uses the tile GEMM from 9 rows (`Q35B_GEMM_MIN`), 32x32x64 2-simdgroup tile for <= 32 rows
  (`Q35B_TILE`), 4..8 rows on packed qvnax (grouped qkv+z, q+k+v, gate+up like the single path).
- `arch/qwen35/batch.rs` (`Q35Batch`): per-slot rollback + MTP commit + chained drafts, one verify pass over all rows
  (per-sequence GDN conv/recurrence + attention in concurrent levels), host acceptance per slot (exact greedy / rejection
  sampling), ONE batch depth chosen by expected tokens / measured cost(total rows) with periodic exploration.
- Single-user 27B output re-checked byte-identical after the kernel-set split. Dev: `Q35B_SKIP=mtp,gdn,attn,mlp,lm`.
- `bench/bench_omlx_isolated.sh`: hidden models are accepted by a direct probe request.

**Next action:** Phase D (vision, WORK-VISION.md). Open concurrency items: admission blocks decode (Flash ~130 ms,
27B ~75 ms per new request); batched MTP for both archs; qmm_tgp N < 4096 occupancy (Flash).
