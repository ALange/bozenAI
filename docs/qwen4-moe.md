# Qwen4-35B-A3B (`qwen4_moe`)

`Qwen/Qwen4-35B-A3B` has the layer design of Qwen3.8 Flash Next (`qwen4_exp`) — gated-delta-net and QSA-indexed attention layers,
4-stream hyper-connections, sparse MoE with a shared expert, one PLE (n-gram) layer, an MTP head, a Qwen3-VL-style vision tower —
at other dimensions:

| | Flash Next | Qwen4-35B-A3B |
|---|---|---|
| hidden / layers | 2560 / 48 | 2048 / 40 |
| attention heads (KV) | 24 (2) | 16 (2) |
| GDN value heads | 48 | 32 |
| hc_lowrank | 320 | 256 |
| experts / top-k / expert width | 512 / 10 / 640 | 256 / 8 / 512 |
| PLE n-gram tables | 6-bit, base 2e7 | 4-bit (oQ4e), base 1e7, padded to 512 |

The kernels hard-code these sizes (as the Flash Next ones do), so this architecture has its **own complete kernel set**
(`kernels::qwen4_moe`, `qwen4_moe_batch`, `qwen4_moe_vlm`, `qwen4_moe_vision`) and arch module (`arch::qwen4_moe`), copied from
Flash Next and re-dimensioned. `config::classify` accepts a `qwen4_moe` config only with exactly this geometry
(`arch::qwen4_moe::dims::check`, names every mismatching field); a `qwen4_moe` config with hidden 2560 is the Flash Next model renamed
and goes to the Flash engine.

## Checkpoints

MLX affine-quantized conversions (`mlx-community/Qwen4-35B-A3B-oQ4e-mtp`, `-oQ6e-mtp`, same tensor names as the Flash Next ones).
The bf16 original (113 GB, HF tensor names, fused expert tensors) is not loaded. The tokenizer is the Qwen3.5 vocabulary:
checkpoints without a top-level `tokenizer.json` use `tokenizer-compat/`. Chat uses the Qwen4 template (`arch::qwen4::prompt`).
The PLE n-gram tables are read as 4- or 6-bit (taken from the tensors); hash multipliers and head sizes are checked against the
checkpoint's own `layer_multipliers` / `ngram_heads_vocab_sizes` at load.

## Verification

* `oracle/dump_reference.py` and `oracle/dump_nll_reference.py` run MLX (oMLX's bundled Python, mlx-vlm `qwen4_exp`) on the checkpoint;
  `bozenai q4m-test` (per-layer, logits, greedy continuation), `bozenai q4m-ppl` (teacher-forced NLL / top-1 / mean |dlogp|) and
  `bozenai q4m-profile` (per-stage GPU time) compare and time it.
* Greedy continuation: 48/48 and 17/17 tokens identical to MLX on two prompts, 29/48 on a third (the model is numerically
  sensitive, see the Flash Next notes: judge by NLL, not by raw logit differences).
* NLL, 1536 tokens: 1.1031 vs MLX 1.0969 (top-1 agreement 93.3%); 6144 tokens (sparse attention regime): 1.1225 vs 1.1275, 93.4%.
* `cargo test`: geometry gate and classification.

## Benchmark (bozenai vs oMLX 0.8.5, same checkpoint, oMLX with MTP and A8 prefill enabled, private instance)

See `bench/results/` (`bench/bench_omlx_isolated.sh Qwen4-35B-A3B-oQ4e-mtp`, `OMLX_NO_VIEW=1` for oMLX >= 0.8.5; 0.8.4 only knows the
architecture as `qwen4_exp`, the script serves a renamed view of the config for it).

Prefill tok/s (code corpus; prose within 1%) / decode tok/s, bozenai (4-bit dense weights, see below) vs oMLX 0.8.5 (MTP + A8 on),
[bench/results/2026-12-04-qwen4-35b-a3b.md](../bench/results/2026-12-04-qwen4-35b-a3b.md):

| context | prefill bozenai | prefill oMLX | decode code bozenai | decode code oMLX |
|---|---|---|---|---|
| 1k | 7741 | 1508 (cold; 5971 prose) | 234 | 228 |
| 4k | 9861 | 10222 | 226 | 199 |
| 16k | 10399 | 11005 | 220 | 198 |
| 64k | 10412 | 10944 | 229 | 179 |
| 128k | 10163 | 10430 | 212 | 140 |

Generation (6 code + 4 prose prompts, TTFT ~66 ms vs 95 ms): code 261 vs 250 tok/s, prose 228 vs 222 tok/s.
Concurrent clients (aggregate tok/s, 1 / 2 / 4 / 8): bozenai 227 / 292 / 415 / 518, oMLX 223 / 268 / 385 / 525.
Status: ahead in decode at every context and up to 4 clients, prefill 3-5% behind from 4k, within 1.5% at 8 clients.
Older oMLX 0.8.4 numbers (Qwen4-Exp loader; first without MTP) are in the sibling result directories.

## Mixed 4/6-bit dense weights

Decode at 8-bit dense weights is bound by weight bytes (about 2.2 GB per token against 0.5 GB of expert reads), so the dense tensors are
re-quantized (activation-weighted least squares from `calib_dense.bin`, made by `bozenai calib`, automatic on first use: ~30 s; sidecars
~20 s once in `~/.cache/bozenai/<model>/`). Which tensor tolerates how many bits was measured one tensor class at a time against the MLX
reference (teacher-forced NLL, 6144 tokens; documentation text, 8-bit baseline 1.1200, MLX 1.1275):

| tensor class (all layers) | 4-bit | 6-bit |
|---|---|---|
| GDN qkv | +0.0074 | |
| GDN z | +0.0035 | |
| GDN out-projection | +0.0063 | |
| shared expert | +0.0053 | |
| HC down | +0.0055 | |
| HC injection | +0.0023 | |
| HC up (K = 256) | +0.03 | |
| attention q/k/v/o | +0.0065 | |
| all of the above together | +0.0143 | +0.0026 .. +0.0048 |

Default: **4-bit** `gdnqkv,gdnz,hcinj` (`BOZEN_DENSE4`) and **6-bit** `gdnout,shared,hcdown` (`BOZEN_DENSE6`); HC up, attention, the
a/b projections and `lm_head` stay as in the checkpoint. Result: documentation NLL 1.1246 (MLX 8-bit reference 1.1275, bozenai 8-bit 1.1200),
Python source NLL 0.3688 (MLX 0.3709, bozenai 8-bit 0.3745), top-1 agreement with MLX 92.2% / 97.5% (8-bit: 93.4% / 98.2%).
Decode +8% over 8-bit (code 260, prose 222 tok/s), prefill +4%. All-4-bit is slightly faster (code 261, prose 228) but costs +0.014 NLL.
`BOZEN_DENSE4=off BOZEN_DENSE6=off` (or `--no-calib`) keeps the checkpoint's weights. `BOZEN_REQD` / `BOZEN_REQD6` simulate a set in the 8-bit
container for quality tests, `BOZEN_D4_LAYERS=lo-hi` restricts the layers (no layer range was clearly more sensitive).

## Quality / speed modes

| mode | NLL on unseen prose (MLX 1.0852) | prefill 4k / 16k | decode code / prose |
|---|---|---|---|
| default (INT8-activation MoE prefill, mixed 4/6-bit dense) | 1.0940 | 10.0k / 10.4k tok/s | 260 / 222 |
| all dense 4-bit | 1.0961 | | 261 / 228 |
| 8-bit dense, A8 prefill (`BOZEN_DENSE4=off BOZEN_DENSE6=off`) | 1.0919 | 10.0k / 10.4k | 247 / 210 |
| `BOZEN_EXACT=1` (8-bit dense, bf16 MoE prefill) | 1.0890 | 8.0k / 8.1k | 247 / 210 |

The default costs +0.005 NLL (0.5%) against the exact mode; the 4/6-bit dense weights account for +0.002 of it, INT8 activations for the rest.

## Notes

* Prefill chunk is 16384 for this model (+8% over 4096 at 8192, another +1.5% at 16k-32k); `prefill_chunk = "auto"` in the config.
* Prefill PLE rows are gathered on the GPU (`ple_prefill`), decode and verify rows as before.
* Adaptive speculation depth has a third state (1 draft) for text where the second draft is rarely accepted.
* Images: the Qwen3-VL-style tower and the M-RoPE kernel set are carried over (hidden 2048 output). Token counts equal oMLX 0.8.5's on
  four prompts (336 / 736 / 740 / 2946) and the descriptions agree (same objects and colours, wording differs in places).
* `--concurrency N` (up to 8): batched kernel set `qwen4_moe_b`. Greedy outputs from concurrent slots are coherent and mostly equal to the
  single-request ones (4/8 identical on short prompts, 3/4 on 3k-token prompts; the rest flip at near-ties because batch composition
  changes rounding). Aggregate throughput with 1 / 2 / 4 / 8 clients: 203 / 271 / 377 / 491 tok/s vs oMLX 0.8.5 (max_concurrent 8)
  223 / 268 / 385 / 525 — ahead at 2 clients, within 2% at 4, 6.5% behind at 8. The batched HC blocks use the GEMM path from 9 rows
  on (the fused matvec path, tuned for Flash Next up to 32 rows, was 15% slower per 24-row round here); batched dense GEMMs stay off
  (2x slower at these row counts). At 8 clients a 24-row round takes 29 ms: MoE ~14, GDN 5.6, HC ~4, MTP 2, attention 1.9.
