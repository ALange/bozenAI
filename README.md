<div align="center">

# BozenAI

### Local LLM inference for Apple Silicon, written from scratch in Rust and Metal

**Faster than MLX-based engines on the same Mac, the same weights and the same prompts.**

[![Rust](https://img.shields.io/badge/100%25-Rust-b7410e?logo=rust&logoColor=white)](#built-from-scratch)
[![Metal](https://img.shields.io/badge/GPU-hand--written%20Metal-0a84ff?logo=apple&logoColor=white)](#how-it-works)
[![Apple Silicon](https://img.shields.io/badge/Apple%20Silicon-M5-555555?logo=apple&logoColor=white)](#requirements)
[![No MLX / Python / llama.cpp](https://img.shields.io/badge/no%20MLX%20%C2%B7%20no%20Python%20%C2%B7%20no%20llama.cpp-2ea44f)](#built-from-scratch)
[![GGUF](https://img.shields.io/badge/loads-MLX%20%2B%20GGUF-8a2be2)](#gguf-files)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

</div>

---

BozenAI is a complete LLM inference engine in a single Rust binary: its own safetensors loader, GPU runtime,
quantized Metal kernels for the M5 tensor units, speculative decoding, tokenizer, chat templates, prefix cache, image
input, batched serving of concurrent requests and an OpenAI-compatible server with a live dashboard. There is **no ML framework underneath**. No MLX, no PyTorch, no Python runtime, no
llama.cpp/GGML, and no C or C++ code.

<table>
<tr>
<td align="center"><b>Qwen3.8-Flash-Next</b><br>decode at 256k context<br><h2>2.1x</h2>faster than oMLX</td>
<td align="center"><b>Qwen3.8-Flash-Next</b><br>prefill<br><h2>+6 to +69%</h2>at every length, 1k-256k</td>
<td align="center"><b>Qwen3.8-27B</b><br>time to first token<br><h2>2.1x</h2>faster (67 vs 143 ms)</td>
<td align="center"><b>Context</b><br>tested up to<br><h2>1M</h2>tokens (Flash Next)</td>
</tr>
<tr>
<td align="center"><b>Inkling-2-Mini</b><br>generation<br><h2>+6 to +9%</h2>(143 / 124 tok/s)</td>
<td align="center"><b>8 concurrent clients</b><br>aggregate throughput<br><h2>+25%</h2>(Flash Next, 282 tok/s)</td>
<td align="center"><b>Image requests</b><br>time to first token<br><h2>2.4-5x</h2>faster (repeated image)</td>
<td align="center"><b>Live dashboard</b><br>in <code>serve</code><br><h2>/</h2>tok/s, TTFT, memory, requests</td>
</tr>
</table>

## Benchmarks: BozenAI vs oMLX

Same-day head-to-head on an **Apple M5 Ultra (256 GB)**. Both engines ran the same model files, the same prompts and
the same client (`bozenai benchmark`, which can also benchmark any OpenAI-compatible server). Sampling was temperature
1.0, top-p 0.95, top-k 20, with thinking off and MTP speculative decoding on in both. oMLX was served alone on a
private port with nothing else using it. The shaded columns are the contexts where BozenAI is faster.

### Qwen3.8-Flash-Next (MoE, oQ6e + MTP): faster at every point

![BozenAI vs oMLX on Qwen3.8-Flash-Next](docs/bench-qwen38-flash-next.png)

| | oMLX | **BozenAI** | |
|---|---|---|---|
| generation, code | 185.3 tok/s | **200.4 tok/s** | +8% |
| generation, prose | 141.2 tok/s | **162.1 tok/s** | +15% |
| time to first token | 152 ms | **118 ms** | -22% |
| prefill 16k / 64k / 128k / 256k (code) | 5,076 / 4,970 / 4,869 / 4,597 | **5,407 / 5,511 / 5,457 / 5,294** | +7 to +15% |
| decode at 128k / 256k (code) | 92.8 / 81.3 | **172.9 / 169.5** | **1.9x / 2.1x** |

BozenAI's decode speed barely drops with context (175 tok/s at 1k, 170 at 256k). It also serves contexts beyond
oMLX's 262,144-token limit: 512k by default, tested to 1,048,576 tokens.

### Qwen4-35B-A3B (MoE, oQ4e + MTP): faster decode and first token, prefill within 5%

![BozenAI vs oMLX on Qwen4-35B-A3B from 1k to 1M tokens of context](docs/bench-qwen4-35b-a3b-1m.png)

Up to the model's full 1M-token context (code prompts, one cold run per point): BozenAI's decode stays at 155 tok/s at 1M where oMLX
drops to 60 (2.6x), and a 1M-token prompt prefills in 2 min 27 s versus 3 min 8 s (+28%). oMLX is 2-7% faster at prefill between 16k and
128k. Raw results: [`bench/results/2026-12-04-qwen4-35b-a3b.md`](bench/results/2026-12-04-qwen4-35b-a3b.md); the image is made by `bench/make_1m_chart.py`.

Against oMLX 0.8.5 on the same `oQ4e-mtp` checkpoint (oMLX with MTP and A8 prefill enabled, private instance). BozenAI ran its
default mixed 4/6-bit dense weights (see [docs/qwen4-moe.md](docs/qwen4-moe.md)); raw output in [`bench/results/2026-12-04-qwen4-35b-a3b.md`](bench/results/2026-12-04-qwen4-35b-a3b.md).

| | oMLX | **BozenAI** | |
|---|---|---|---|
| generation, code | 250 tok/s | **256-260 tok/s** | +2 to +4% |
| generation, prose | 222 tok/s | **222-224 tok/s** | level |
| time to first token | 95 ms | **67 ms** | -30% |
| prefill 1k / 4k / 16k / 64k (code) | 1,508 (cold) / 10,222 / 11,005 / 10,944 | **7,700 / 9,400-10,400 / 10,400-10,700 / 10,400** | 1k: +25% (oMLX warm 5,971); 4k-64k: -5% to +2% |
| decode at 16k / 64k / 128k (code) | 198 / 179 / 140 | **219 / 222 / 212** | +11% / +24% / +51% |
| aggregate, 1 / 2 / 4 / 8 clients | 223 / 268 / 385 / 525 | **227 / 292 / 415 / 518** | ahead to 4 clients, -1% at 8 |

Quality (teacher-forced NLL over 6,144 tokens, lower is better; MLX reference / BozenAI default): documentation text 1.1275 / 1.1246,
Python source 0.3709 / 0.3688, unseen prose 1.0852 / 1.0940 (0.8% above MLX; BozenAI's own 8-bit run is 1.0919 and exact mode 1.0890).
The mixed 4/6-bit dense weights are chosen per tensor class from measured sensitivity; the default costs about +0.5% NLL against
the exact mode (`BOZEN_EXACT=1`: checkpoint weights, bf16 MoE prefill, about 20% slower prefill).

### Qwen3.8-27B (dense, 4-bit + MTP)

![BozenAI vs oMLX on Qwen3.8-27B](docs/bench-qwen38-27b.png)

BozenAI leads on generation speed (+11% code, +7% prose), time to first token (2.1x), short-prompt prefill (+16 to
+30% at 1k) and decode at almost every context length (+7 to +16%). oMLX is still up to 7% faster at prefilling long
prompts (from 64k on code, from 16k on prose). Our attention kernel is faster than MLX's at those lengths, but MLX's quantized matmul has a
small edge.

### Inkling-2-Mini (looped MoE, 8-bit trunk + nvfp4/mxfp8 experts, DSpark speculation)

| | oMLX | **BozenAI** |
|---|---|---|
| generation, code / prose | 134.4 / 114.3 tok/s | **142.5 / 124.3 tok/s** |
| time to first token (short prompts) | 155 / 169 ms | **88 / 85 ms** |
| prefill 1k | 1,772 / 3,038 tok/s | **4,697 / 4,697 tok/s** |
| prefill 16k | 5,633 / 5,682 | **5,769 / 5,774** |
| prefill 64k | 4,910 / 4,977 | 4,907 / 4,916 (tie) |
| decode at 16k | 109.9 / 110.7 | **124.3 / 111.7** |
| decode at 64k | 98.1 / 98.6 | 97.4 / **102.2** |

Both use the checkpoint's own DSpark block drafter (oMLX's settings: adaptive depth up to 5). Details:
[`bench/results/2026-12-01-inkling2.md`](bench/results/2026-12-01-inkling2.md), design notes in
[`docs/inkling2.md`](docs/inkling2.md).

### Concurrent clients (`serve --concurrency 8` vs oMLX with `max_concurrent_requests = 8`)

Aggregate decode throughput of 1 / 2 / 4 / 8 clients sending code and prose prompts at the same time:

| | oMLX | **BozenAI** |
|---|---|---|
| Qwen3.8-Flash-Next | 148 / 177 / 207 / 226 tok/s | **172 / 185 / 248 / 282 tok/s** |
| Qwen3.8-27B | 100 / 135 / 200 / 251 tok/s | **108 / 168 / 229 / 273 tok/s** |
| Inkling-2-Mini | 117 / 115 / 178 / 260 tok/s | **125 / 178 / 243 / 294 tok/s** |

### Concurrent image requests (`serve --concurrency 8` vs oMLX with `max_concurrent_requests = 8`)

Aggregate decode throughput of 1 / 2 / 4 / 8 clients each describing small / medium / large images (repeated images,
new question each time); every request's time to first token was lower too:

| | oMLX | **BozenAI** |
|---|---|---|
| Qwen3.8-Flash-Next | 117 / 150 / 161 / 204 tok/s | **146 / 180 / 234 / 277 tok/s** |
| Qwen3.8-27B | 83 / 131 / 184 / 223 tok/s | **97 / 153 / 215 / 240 tok/s** |
| Inkling-2-Mini | 114 / 125 / 165 / 242 tok/s | **124 / 182 / 244 / 287 tok/s** |

### Image requests (repeated image, new question each time)

| | oMLX TTFT (small / medium / large image) | **BozenAI TTFT** | decode oMLX / **BozenAI** |
|---|---|---|---|
| Qwen3.8-Flash-Next | 253 / 163 / 720 ms | **107 / 119 / 159 ms** | 126-149 / **158-166 tok/s** |
| Qwen3.8-27B | 316 / 242 / 747 ms | **74 / 88 / 145 ms** | 83-92 / **93-108 tok/s** |
| Inkling-2-Mini | 167 / 208 / 300 ms | **55 / 64 / 84 ms** | 117-129 / **122-148 tok/s** |

Raw outputs, methodology and the chart generator are in [`bench/results/`](bench/results) and
[`bench/make_h2h_chart.py`](bench/make_h2h_chart.py). Run-to-run variation on long runs is up to ~10% (thermal state).

## Supported models

| Model | Architecture (`model_type`) | Weights | Context | Status |
|---|---|---|---|---|
| **Qwen3.8-Flash-Next** | `qwen4_exp` (a `qwen4_moe` checkpoint with this geometry is the same model renamed): 48-layer hybrid MoE (gated-delta-net + sparse attention, 512 experts, hyper-connections, MTP) | MLX affine 6-bit (`oQ6e-mtp`) or GGUF; auto-derived 4-bit sidecars | **up to 1M** (native 256k) | Main target, fastest; images; `--concurrency` |
| **Qwen3.8-27B** | `qwen3_5`: dense, 48 gated-delta-net + 16 full-attention layers, MTP | MLX affine 4-bit (g64) or GGUF | 256k | Supported; images; `--concurrency` |
| **Inkling-2-Mini** | `inkling2_loop`: 24-layer looped MoE (layers 6-17 run 3 times), 128 experts top-8, relative-band attention, nvfp4/mxfp8 experts, DSpark drafter | MLX oQ8 (8-bit affine trunk, native nvfp4/mxfp8 experts) | 1M | Supported; images; `--concurrency` ([docs/inkling2.md](docs/inkling2.md)) |
| **Qwen4-35B-A3B** | `qwen4_moe`: 40-layer hybrid MoE of the Flash Next design at its own dimensions (hidden 2048, 256 experts / top-8, 4-bit n-gram PLE tables, MTP), own kernel set | MLX affine (`oQ4e-mtp`; `oQ6e-mtp` also loads); calibrated mixed 4/6-bit dense weights built on first start; the bf16 original and the plain MLX 8-bit conversions are not loaded | 256k+ (1M configured) | MTP speculation, prefix cache, images and `--concurrency` (up to 8); NLL within 1% of the MLX reference on three test texts; `BOZEN_EXACT=1` runs the checkpoint weights ([docs/qwen4-moe.md](docs/qwen4-moe.md)) |
| **Qwen4 (dense)** | `qwen4`: gated-delta-net + QSA-indexed attention, 4-stream hyper-connections, dense SwiGLU MLP (transformers PR #51678) | MLX affine | 256k+ | Supported for the Flash-Next block geometry, text only, own chat template (reasoning effort, `tool` role) and `tokenizer-compat/` fallback, no `--concurrency` / MTP yet; verified against transformers on random-weight models, not on real weights ([docs/qwen4.md](docs/qwen4.md)) |
| **EmbeddingGemma 2** | `embedding_gemma2`: multimodal embedding model (text, image, video, audio -> one 768-dim vector): 24-layer bidirectional Gemma encoder with per-layer inputs, Gemma 4 vision tower, conformer audio tower | MLX affine 8-bit text tower, bf16 towers | 8192 tokens per input (up to 32768 with `max_length`) | `bozenai embed` and `POST /v1/embeddings` with oMLX's request shapes; verified against mlx-vlm / oMLX ([docs/embedding-gemma2.md](docs/embedding-gemma2.md)) |

**Embedding models** are served on `POST /v1/embeddings` instead of the chat endpoint. **EmbeddingGemma 2** embeds text, images, audio
clips (WAV) and video frames into one 768-dim vector space, accepts oMLX's request shapes (`input`, content parts, `items`
with `text` + `image` + `audio`, `dimensions`, `max_length`, `truncation`, base64 output) and is faster than oMLX on every
input size measured (e.g. 8192 tokens: 114 vs 178 ms; images 1.1-1.4x). Vectors match mlx-vlm / oMLX (cosine >= 0.9996 for
text, 0.99994 for images, 0.99998 for audio). Details, verification and benchmark table: [docs/embedding-gemma2.md](docs/embedding-gemma2.md).

```sh
bozenai embed --model embeddinggemma-2-oQ8e --image cat.png "a photo of a cat" "quarterly revenue"   # vectors / cosine similarities
bozenai serve --model embeddinggemma-2-oQ8e                                                             # POST /v1/embeddings
```

Vision is detected from the checkpoint (`vision_config`): each model's vision tower (Qwen3-VL for the Qwen models,
Inkling 2's own tower) runs on its own kernel set, image features are cached by content, and the prefix cache keys
images by content so a repeated image is never re-encoded.

The architecture is detected from `config.json`. A checkpoint without a matching kernel set is reported and refused,
never run incorrectly. Each architecture has its own complete set of Metal kernels, tuned for its shapes.

## GGUF files

BozenAI also runs **llama.cpp GGUF files** of the supported architectures (`qwen35` = Qwen3.8-27B, `qwen4exp` =
Qwen3.8-Flash-Next), including split sets (`*-00001-of-0000N.gguf`):

```sh
bozenai chat --model ~/models/Qwen3.8-27B-Q4_K_M.gguf "Hi"     # converts once on first use, then runs natively
bozenai convert ~/models/Qwen3.8-27B-Q8_0.gguf                  # or convert explicitly
bozenai models                                                  # lists .gguf files and whether they are converted
```

- **Every GGML type decodes:** F32/F16/BF16, Q4_0/Q4_1/Q5_0/Q5_1/Q8_0, Q2_K-Q6_K, IQ1_S/IQ1_M, IQ2_XXS/XS/S,
  IQ3_XXS/S, IQ4_NL/XS, TQ1_0/TQ2_0 and MXFP4. The decoders are bit-identical to llama.cpp's reference.
- **Converted once, then native speed.** On first use the file is decoded, llama.cpp's export transforms are inverted,
  and the weights are re-encoded in the layout BozenAI's kernels run (27B: 4-bit; Flash Next: 6/8-bit). The result is
  cached in `~/.cache/bozenai/gguf/`. Conversion takes ~15 s for a 27B file, and the converted model runs exactly as
  fast as the native one.
- **Quality:** an F16 / Q8_0 GGUF converts to essentially the same model as the native checkpoint (token-identical
  greedy output on the test prompts). Lower-bit GGUFs (Q4_K_M, IQ4_XS, ...) are re-quantized once more, so expect
  roughly the quality of the GGUF itself plus one 4-bit re-quantization. For the best result, start from Q8_0 or F16.
- GGUFs of other architectures are reported as unsupported.

## Built from scratch

- **Pure Rust + Metal Shading Language.** About 20k lines of Rust and 30k lines of hand-written Metal kernels; shaders
  compile at runtime, so no Xcode is needed.
- **No ML framework, no runtime dependencies.** No MLX, PyTorch, Python, llama.cpp/GGML or C++. The only crates are
  thin system bindings and parsing: `objc2` / `objc2-metal` (Metal API), `libc` and `memmap2` (zero-copy weight
  mapping) and `serde_json` (config files).
- **Its own everything:** safetensors and GGUF readers, residency-set memory management, byte-level BPE tokenizer, chat
  formatting, sampler, prefix cache, HTTP server.

## Requirements

- **Apple Silicon with Metal 4 tensor operations** (M5 family). Developed and tested on an **M5 Ultra with 256 GB** on
  macOS 26. Other chips are untested.
- **Rust** stable (edition 2024).
- **Memory:**
  - **Qwen3.8-Flash-Next:** ~131 GB wired for weights plus ~25 KB of KV cache per token (about 160 GB for the
    default 512k context).
  - **Qwen4-35B-A3B:** ~37 GB wired for weights plus the KV cache (roughly 25 KB per token for the ten attention layers).
  - **Qwen3.8-27B:** ~17 GB of weights plus ~14 GB of tile-repacked verify weights, plus 64 KB of KV cache per
    token (about 50 GB at 256k).
- **Disk** (Flash Next only): about 70 GB for the optimized 4-bit weight sidecars, built once in `~/.cache/bozenai`.
  Qwen4-35B-A3B: about 35 GB of weights (`oQ4e`) plus ~1 GB of calibrated dense-weight sidecars, built on the first start (~1 minute).

## Quick start

```sh
git clone https://github.com/ALange/bozenAI.git && cd bozenAI
cargo install --path crates/bozenai-cli      # installs the `bozenai` binary into ~/.cargo/bin

bozenai models                                # lists the models it found (* = default)
bozenai chat "Write a haiku about Kraków."    # one answer, then exit
```

BozenAI finds models in `~/.omlx/models` and `~/.cache/bozenai/models`. Pass `--model /path/to/model` (or a unique part
of its directory name) to pick one, or set `model` / `model_dirs` in the config file.

On **first start with Flash Next**, BozenAI collects activation statistics and builds activation-weighted 4-bit sidecars
of the experts and dense weights. This takes a few minutes once, and the results are cached in `~/.cache/bozenai`.
`--no-calib` skips it and runs the checkpoint's original weights.

## Usage

### Chat

```sh
bozenai chat                                   # interactive; /reset clears the conversation, /quit exits
bozenai chat "Explain MoE routing"             # one-shot: answer on stdout, timing on stderr
bozenai chat --model Qwen3.8-27B "Hi"          # pick a model by part of its name
cat report.md | bozenai chat --no-think        # prompt from stdin
bozenai chat --image photo.jpg "What is in this picture?"   # vision models (all three)
```

### OpenAI-compatible server

```sh
bozenai serve                                  # http://127.0.0.1:8080/v1, 524,288-token context
bozenai serve --port 8000 --ctx 1048576 --think
bozenai serve --concurrency 8                  # up to 8 requests decoded together (65,536-token context per request)
```

**Several models at once.** `serve` exposes every installed model from one endpoint (like oMLX): requests are routed by the
`model` field, a model loads on its first request, and the **Models** tab of the dashboard loads and unloads models and edits
their settings (context, sequence slots, prefix cache, default sampling, thinking, pinned, autoload). Models are evicted least
recently used to stay inside `--memory-gb`; chat and embedding models can be loaded side by side. Details and the admin API:
[docs/multi-model.md](docs/multi-model.md).

```sh
bozenai serve --model Qwen4-35B-A3B --memory-gb 120 --api-key secret   # preload one model, others load on demand
curl -X POST http://127.0.0.1:8080/admin/api/models/Qwen3.8-27B-Uncensored-MLX/load -H 'Authorization: Bearer secret'
```

Open `http://127.0.0.1:8080/` for the **live dashboard**: decode and prefill tok/s, time to first token, active and
queued requests, prefix-cache hits, memory and the recent request log, updated every second (JSON at `/metrics`,
server-sent events at `/metrics/stream`).

```sh
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "Write a Rust LRU cache."}],
  "max_tokens": 512, "stream": true, "temperature": 1.0, "top_p": 0.95, "top_k": 20
}'
```

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="unused")
r = client.chat.completions.create(model="bozenai", messages=[{"role": "user", "content": "Hi"}],
                                   extra_body={"chat_template_kwargs": {"enable_thinking": False}})
print(r.choices[0].message.content)
```

Supported request fields: `messages`, `max_tokens` / `max_completion_tokens`, `stream` (with usage in the final chunk),
`temperature`, `top_p`, `top_k`, `seed`, `chat_template_kwargs.enable_thinking`, `reasoning_effort` (none / low /
medium / high / xhigh), `tools` with `tool_calls` / `tool` messages in the history (all three models, rendered exactly
as each checkpoint's chat template; responses carry OpenAI `tool_calls` with arguments typed from the tool's parameter
schema and `finish_reason: "tool_calls"`, also streamed), and images as `image_url` data URIs
(OpenAI style) or base64 `image` blocks (Anthropic style). Endpoints: `POST /v1/chat/completions`, `GET /v1/models`,
`POST /v1/embeddings`, `GET /` (dashboard), `GET /metrics`, `GET /metrics/stream`, `/admin/api/models` (load, unload, settings).

### Benchmark

```sh
bozenai benchmark                              # code + prose generation, then prefill/decode at long contexts
bozenai benchmark --ctx 4096,65536,262144 --reps 1
bozenai benchmark --url http://127.0.0.1:8000 --api-key KEY --model NAME   # same workload against another server
bozenai benchmark --url http://127.0.0.1:8080 --clients 1,2,4,8             # concurrent clients
bozenai benchmark --url http://127.0.0.1:8080 --image bench/vision_small.png,bench/vision_large.jpg   # image requests
bench/bench_omlx_isolated.sh <model-dir-name> --reps 1 --ctx 1024,16384,65536   # oMLX alone on a private port
python3 bench/make_h2h_chart.py bozenai.txt omlx.txt chart.html 2026-11-30 "Model name"   # the charts above
```

### Configuration

Every option can be given on the command line, as an environment variable, or in `~/.config/bozenai/config.toml`
(precedence in that order). `bozenai config init` writes a commented file with all defaults, and `bozenai config` shows
the effective settings. `bozenai help <mode>` lists every option.

```toml
model = "Qwen3.8-Flash-Next"   # default model: a path, or a unique part of a directory name

[sampling]
temperature = 1.0    # 0 = greedy
top_p = 0.95
top_k = 20

[serve]
host = "127.0.0.1"
port = 8080
ctx = 524288
thinking = false
prefix_cache_gb = 24
```

## How it works

```
crates/
  metal-rt/      Metal device, buffers, residency sets (objc2-metal bindings)
  weights/       safetensors parser; shards are memory-mapped and wrapped as GPU buffers without copying
  kernels/       Metal kernels per architecture (src/<arch>/msl, compiled at runtime) + Rust launchers
  bozenai-cli/   models (src/arch/<arch>), speculative decoding, tokenizer, chat templates, prefix cache,
                 server, config, benchmarks, correctness tools
```

- **Tensor-unit kernels for M5.** Quantized GEMMs decode 4/6-bit weights straight into tensor-op fragments. Prefill
  attention keeps scores, softmax and output in registers; on Qwen3.8-27B at 256k it runs 1.2x faster than MLX's
  SDPA.
- **Speculative decoding with the model's own MTP head.** Drafts are sampled from the head's distribution and verified
  with exact rejection sampling, so sampled output follows the model's distribution exactly; greedy output is
  token-identical to plain decoding. An adaptive depth controller picks the number of drafts per round (up to 4 on
  27B). The verification loop stays on the GPU, with one host sync per round.
- **Cheap verification.** On 27B the 2-8-row verify pass uses tile-repacked int4 weights with grouped projections
  (q+k+v, gate+up with fused SwiGLU); on Flash Next the gated-delta-net state commits are deferred.
- **Long context.** Sparse top-2048 attention on Flash Next and split-K GQA decode attention on 27B keep decode nearly
  flat in context length. The MTP head is primed with the whole prompt during prefill, so draft acceptance holds at
  256k.
- **Pipelined prefill.** Prefill runs in chunks; the CPU prepares the next chunk while the GPU runs the current one.
  The gated-delta-net recurrence uses a software-pipelined kernel.
- **Prefix cache** (all three models). Repeated system prompts, chat history and images are not re-processed.
- **Concurrent requests.** `--concurrency N` switches to a separate batched kernel set (the single-user kernels are
  untouched): every active request's speculative rows go through one GPU pass, with per-request attention and state
  updates running side by side. Inkling-2-Mini also drafts for all requests in one pass and keeps its sliding-window
  layers' KV in 2,048-row rings (about 2.5 GB per 64k-token slot instead of 13 GB). Image requests join the batch
  too: their prompt is prefilled as on the single-request path (with the prefix cache), and each sequence keeps its own
  M-RoPE position table during the batched rounds.
- **Vision.** A from-scratch Qwen3-VL vision tower (exact port of the reference image resizing, 2-D rotary, M-RoPE
  positions for the language model) on its own kernel set.
- **Inkling-2-Mini.** The looped architecture runs on its own kernel set: expert weights in nvfp4/mxfp8 decoded on the
  fly, the checkpoint's DSpark block drafter for speculative decoding (exact acceptance, adaptive depth), and prefill
  on the tensor units (grouped expert GEMMs, register-resident flash attention with the model's relative-band scoring).

**Correctness is tested, not assumed.** Every layer and every end-to-end output is checked against the reference
implementation (MLX / mlx-vlm, used only as a test oracle). Greedy outputs are token-identical to the reference on the
golden prompts, and verify rows are bit-checked against plain decoding. `bozenai help dev` lists the test and profiling
commands.

## Long context (Flash Next)

Qwen3.8-Flash-Next is trained to 262,144 positions; BozenAI runs it to **1,048,576** without RoPE scaling.
Measured with `bozenai long-eval`:

- **Next-token loss:** with the full history, loss on text at 300k-1M tokens stays *lower* than with only 32k tokens of
  history, so the extra context keeps helping.
- **Needle retrieval:** a passphrase is found from 131k, 262k, 393k, 514k and 1.03M tokens back.
- **Prefill:** a 1M-token prompt prefills in about 4 minutes.

Details: [`bench/results/2026-11-28-long-reasoning.md`](bench/results/2026-11-28-long-reasoning.md).

## Limitations

- Five chat model families so far: Qwen3.8-Flash-Next, Qwen3.8-27B, Qwen4-35B-A3B, Qwen4 (dense, text only) and Inkling-2-Mini, plus the EmbeddingGemma 2 embedding model.
- Qwen4-35B-A3B: prefill is 3-5% behind oMLX 0.8.5 from 16k tokens on, and only the MLX `oQ` conversions load (not the plain MLX 8-bit ones).
- Tested on one machine (M5 Ultra, 256 GB).

## License

Copyright 2026 **Adam Lange**. Licensed under the [Apache License 2.0](LICENSE).

You are welcome to use, fork and improve BozenAI, including commercially. Under the license, forks and redistributions
must keep the [`NOTICE`](NOTICE) file (which credits BozenAI and links to this repository) and the copyright notices,
and must mark the files they changed.

## Acknowledgements

- [oMLX](https://github.com/jundot/omlx) (Apache-2.0) was the performance reference. Several kernel designs follow it:
  sparse tensor-unit attention, the pipelined gated-delta-net recurrence and the packed int4 verify GEMM.
- [MLX](https://github.com/ml-explore/mlx) (MIT) was the numerical reference for testing, and some GEMM and attention
  kernels follow its designs.

Details are in [NOTICE](NOTICE).
