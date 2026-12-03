# EmbeddingGemma 2 (`embedding_gemma2`)

A multimodal **embedding** model: text, images, video frames and audio clips all map to one L2-normalised 768-dimensional vector.
`bozenai serve --model <dir>` serves it on `POST /v1/embeddings` (it is not a chat model); `bozenai embed` embeds from the command line.
Checkpoint tested: `Jundot/embeddinggemma-2-oQ8e` (MLX affine 8-bit text tower, bf16 vision and audio towers).

## Architecture (what the kernels implement)

* **Text tower** (24 layers, hidden 512, bidirectional): per layer `x += post_attn_norm(attn(input_norm(x)))`,
  `x += post_ff_norm(gelu_tanh-gated MLP(pre_ff_norm(x)))`, then a per-layer-input block
  `x = (x + norm(proj(gelu(gate(x)) * pli[l]))) * layer_scalar`. `pli = RMSNorm(per_layer_model_projection(embeddings) * hidden^-0.5)`
  is computed once from the (media-merged) embeddings. Attention: 4 query heads, GQA (2 KV heads, head_dim 256; the full-attention layers
  5/11/17/23 have 1 KV head of head_dim 512), q/k RMSNorm, v RMSNorm without scale, split-half RoPE (theta 10 000 sliding / 1 000 000
  full), scale 1, **sliding window |i-j| <= 512** on 20 layers and full attention on 4, no causal mask. Output: final norm, a 512->768
  projection, **mean pooling over all tokens**, L2 normalisation.
* **Vision tower** (Gemma 4 encoder, 16 layers, hidden 768, 12 heads): 16x16 patches, a position-embedding table indexed by (x, y),
  2-D RoPE (base 100: x rotates the first half of each head, y the second), bidirectional attention, 3x3 average pooling, `x sqrt(768)`,
  RMSNorm + a quantized 768->512 projection (`embed_vision`). An image becomes `<|image> <n soft tokens> <image|>` in the prompt
  (n <= 280); a video frame uses the 140-token budget.
* **Audio tower** (Gemma 4 conformer, 12 layers, hidden 1024, 8 heads): 16 kHz log-mel features (128 bins, 20 ms frames, 10 ms hop), two
  stride-2 convolutions (4x time subsampling = one soft token per 40 ms), per layer macaron FFN, **local attention** (12-key causal
  window, sinusoidal relative-position bias, logit softcap 50), a causal depthwise light convolution and a second FFN, every projection
  with learned clip bounds; output projection to 1536 and a quantized 1536->512 projection (`embed_audio`). The reference computes this
  tower in fp32 with bf16 weights, and so does bozen.

Soft tokens replace the placeholder rows of the text tower's input (`<|image|>`, `<|video|>`, `<|audio|>` ids are looked up as pad
first, as the reference does). Everything runs on Metal kernels written for this architecture (`crates/kernels/src/egemma2/`): tensor-unit
GEMM for the 8-bit weights and the bf16 vision weights, a tensor-unit flash attention with sliding window and per-sequence segments,
and fp32 kernels for the audio tower. Several short texts are packed into one pass (attention and pooling stay inside each sequence).

## API

`POST /v1/embeddings` accepts the request shapes of oMLX for this model:

```jsonc
{"model": "...", "input": "text"}                                   // one text
{"model": "...", "input": ["a", "b", "c"]}                          // a batch of texts -> three vectors
{"model": "...", "input": [{"type": "text", "text": "..."},         // content parts = ONE multimodal input
                           {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}},
                           {"type": "input_audio", "input_audio": {"data": "<base64 wav>", "format": "wav"}}]}
{"model": "...", "items": [{"text": "..."}, {"image": "data:..."}, {"text": "...", "image": "data:...", "audio": "data:audio/wav;base64,..."}]}
```

* An item may combine `text`, one `image` and one `audio`; the prompt is `text<|image|><|audio|>` (the model's chat template), or, if
  the text already contains `<|image|>` / `<|video|>` / `<|audio|>`, the text places them itself.
* Extension (not in oMLX): **video** as `{"type": "video", "frames": ["data:image/...", ...]}` (content part) or `"video": {"frames": [...]}`
  (item). At most 32 frames are used (uniformly sampled). Video *files* are not decoded.
* Media must be inline (`data:` URIs; audio also as bare base64). Remote URLs and file paths are never fetched. Audio must be WAV
  (PCM 8/16/24/32-bit or float; any channel count and sample rate, mixed down / resampled to 16 kHz; at most 30 s are used).
* `dimensions` (cut to the first n components and renormalise), `max_length` (default 8192, at most 32768), `truncation` (default true;
  false encodes the whole text), `encoding_format` (`float` | `base64` little-endian f32). Media inputs that exceed `max_length` are refused.
* Response: `{"object": "list", "data": [{"object": "embedding", "index": i, "embedding": [...]}], "model", "usage": {"prompt_tokens", "total_tokens"}}`.
* Errors are HTTP 400 with `{"error": {"message": ...}}`.

CLI: `bozenai embed [--model M] [--json] [--image FILE]... [--audio WAV]... [--video-frames F1,F2,...]... TEXT...` prints the vectors (or, for
several inputs, their cosine similarities).

## Verification

Reference: the mlx-vlm implementation that oMLX serves (the tools below use oMLX's bundled Python; nothing is installed).

| check | command | result |
|---|---|---|
| tokenizer (10 tricky strings incl. byte fallback, specials, emoji) | `bozenai eg2-tok-test <model> oracle/golden/egemma2` | identical ids |
| text tower, per layer + vectors | `bozenai eg2-test <model> oracle/golden/egemma2` | vector cosine 0.9996 - 0.99996; packed batch the same |
| vision tower + final vector | `bozenai eg2-vision-test <model> oracle/golden/egemma2 bench/vision_{small,medium}.png bench/vision_large.jpg` | cosine 0.99994 (PNG), 0.9987 (JPEG: ImageIO and PIL decode JPEG slightly differently) |
| audio tower + final vector | `bozenai eg2-audio-test <model> oracle/golden/egemma2 bench/speech_16k.wav` | features 6e-6, layers 2e-4 - 1e-3, cosine 0.99998 |
| video | `bozenai eg2-video-test <model> oracle/golden/egemma2` | cosine 0.99995, same token count |
| API parity with oMLX (private instance) | `EMBED_SCRIPT=embed_parity.py bench/bench_omlx_embed.sh <model> --save omlx.json` + `bench/embed_parity.py` | every shared case cosine >= 0.9996, identical token counts; oMLX answers audio only when `embedding_audio_enabled` is set |
| API behaviour | `bench/test_embed_api.py <url> <model> <image> <wav> <frames>` | 24 checks |

Regenerate the reference dumps with `oracle/dump_egemma2_{reference,vision,audio,video}.py` (they write to `oracle/golden/egemma2/`, which is git-ignored).

## Speed (M5 Ultra; `bench/bench_embed.py` against `bozenai serve` and a private oMLX instance; shared oMLX stopped during the runs and restarted after)

Cold = first request of a fresh process (bozen warms up text, image and audio paths at startup, ~1 s), hot = median of 9 after warm-up. HTTP, one request at a time.

| input | bozen cold / hot | oMLX cold / hot |
|---|---|---|
| text, 28 tokens | 60 / **5.5 ms** | 56 / 6.1 ms |
| text, 153 tokens | 12 / **7.5 ms** | 20 / 8.3 ms |
| text, 528 tokens | 14 / **10.4 ms** | 20 / 11.1 ms |
| text, 2053 tokens | 31 / **24.2 ms** | 37 / 28.0 ms |
| text, 8192 tokens | 126 / **114 ms** | 183 / 178 ms |
| 32 short texts in one request | | hot **12.6** vs 16.6 ms |
| image 640x480 (270 tokens) | 40 / **38.5 ms** | 69 / 52.1 ms |
| image 1037x691 (264 tokens) | 45 / **45.2 ms** | 59 / 58.7 ms |
| image 2000x1500 JPEG (270 tokens) | 70 / **66.2 ms** | 71 / 72.3 ms |

(The 28-token cold figure is dominated by the GPU leaving its idle power state; it is the one row where oMLX is ~4 ms ahead.) The text tower is
latency-bound below ~500 tokens (about 19 dispatches per layer; Q/K/V and gate/up projections run concurrently); an image costs ~8-30 ms of CPU decode /
resize, ~25 ms in the vision tower and ~10-15 ms in the text tower. An embedding model has no generation phase, so "prompt processing" is the whole job.

## Limits

* Video files are not decoded (frames only); audio must be WAV.
* JPEG decoding goes through macOS ImageIO, which differs from PIL by small amounts (cosine 0.9987 on the test photo).
* The tower weights are bf16; only the text tower and the two `embed_*` projections are quantized in the tested checkpoint.
