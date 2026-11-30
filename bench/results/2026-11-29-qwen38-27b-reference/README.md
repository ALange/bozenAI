# Qwen3.8-27B reference on oMLX (MTP enabled)

Machine: M5 Ultra, 256 GB, macOS 26. Client: `bozenai benchmark --url` (same client used for the Flash-Next comparison).
Sampling: temperature 1.0, top_p 0.95, top_k 20, thinking off. Long-context prompts: oMLX `code_mixed` / `novel_en`,
cut to exact token counts, 200 generated tokens.

## Config fix needed to get here

oMLX ships MTP **off** per model and refuses to attach the head unless it finds `mtp.*` weights in the checkpoint:

1. `~/.omlx/model_settings.json`: `models["Qwen3.8-27B-Uncensored-MLX"].mtp_enabled = true`
   (was `false`; Flash-Next had it `true`, which is why MTP worked there).
2. The checkpoint keeps its MTP head in a separate, unprefixed sidecar
   (`mtp/model.safetensors`, keys `fc.weight`, `layers.0.*`, bf16, 849 MB), but oMLX's gate
   (`utils/model_loading.py:_checkpoint_has_mtp_weights`) only looks for keys starting with `mtp.`,
   `language_model.mtp.`, `model.mtp.`, … → it declared "no MTP weights" and skipped the head.
   Fix: the 15 tensors were copied unchanged (bf16, verified byte-identical) into `mtp.*`-prefixed keys in a new
   shard `model-00004-of-00004.safetensors`, and that shard was added to `model.safetensors.index.json`.
   The head must stay **bf16**: the oQ quantization config is global 4-bit for the backbone, but the MTP module is
   not quantized, so packed 4-bit + scales/biases is rejected ("16 parameters not in model").

Revert: restore `~/.omlx/model_settings.json` and the model's `model.safetensors.index.json` from
`/tmp/model_settings.json.bak` / `/tmp/27b.index.json.bak`, delete `model-00004-of-00004.safetensors`.

Effect of the fix (200-token greedy request, warm): decode **41.9 / 44.3 tok/s without MTP → 124.8 / 127.4 / 128.2 tok/s
with MTP**; oMLX reports 91.8 % draft acceptance, 3.85 tokens/cycle, adaptive depth up to 4.

## Reference numbers (oMLX, MTP active, warm)

generation (after warm-up, 2 passes):

| kind | decode mean | median | min | max | n | ttft |
|---|---|---|---|---|---|---|
| code | **127.3 tok/s** | 126.4 | 105.0 | 139.3 | 12 | 141 ms |
| prose | **88.5 tok/s** | 91.1 | 76.0 | 97.7 | 8 | 139 ms |

long context (prefill = time to first token; 200 tokens generated):

| ctx | pp code | tg code | pp prose | tg prose |
|---|---|---|---|---|
| 1,024 | 1,526 tok/s | 106.3 | 1,561 | 76.7 |
| 16,384 | 1,916 | 77.5 | 1,897 | 72.1 |
| 65,536 | 1,551 | 77.4 | 1,546 | 65.4 |
| 262,144 | 869 | 40.9 | 867 | 33.5 |

Notes: prefill is the weak spot (1.5–1.9k tok/s, 869 at 262k = 301 s), decode decays with context
(106 → 41 tok/s code). Long-context numbers are single-run.

## Measurement hygiene

`omlx start` serves every model under `~/.omlx/models`; another client asked for Flash-Next (141 GB) mid-run twice and
poisoned the numbers. Use `bench/bench_omlx_isolated.sh <model>`: it stops the shared server, serves **only** the
chosen model from a temp model-dir on a private port, warms it, benchmarks, audits the log
(model loads / request count / concurrent-batch events), then restores the shared server.
