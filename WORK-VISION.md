# WORK: vision (image input) — Flash-Next, 27B, Inkling2

> Live state. Plan: auto-detect (config `vision_config` + `image_token_id`), own kernel sets, beat oMLX on image requests.
> oMLX numbers only from `bench/bench_omlx_isolated.sh` (OMLX_RESTART=1).

## Current status (2026-11-30)

**Flash-Next vision works end to end** (`chat --image F`, serve `image_url` data URIs / Anthropic base64 images).
- `src/vision.rs` (model-agnostic): ImageIO decode (+EXIF orientation), exact port of PIL's 8-bit resampler (LANCZOS
  2048-side pre-scale like oMLX, BICUBIC smart_resize), normalization, merge-order patches, `rope_index` (Qwen3-VL
  get_rope_index), `expand_pads`, base64 / data URIs. `vision-pre-test`: pixel_values bit-identical to mlx_vlm
  (640x480 and a resized 1037x691 image).
- ViT: `kernels::qwen4_exp_vision` (vit.metal: tensor-op GEMM fp32-out, bias/GELU epilogues with MLX's per-op bf16
  rounding, LayerNorm, 2D rotary + head split, non-causal flash attention d=72 padded to 80, scatter) +
  `arch/qwen4_exp/vit.rs` (weights copied from the checkpoint on first image; patch weight summed over T).
  `vit-test <model> <golden>`: pre-merger rel_rms vs fp32 reference 6.5e-2 = MLX-bf16's own 6.7e-2 (same accuracy).
  oracle: `oracle/vision_ref.py` (vision tower only, VREF_F32=1 for the fp32 reference).
- LM: third Flash kernel set `qwen4_exp_v` (`qwen4_exp_vlm/msl`): attn_prep / idx_prep / idx_pool(_ctrl) take M-RoPE
  positions from a per-sequence table [len][3] + decode delta (buffers 20/21, `Kernels::set_rope`), `vision_scatter`
  writes image features into the 4 HC streams of the pad rows during prefill (`SeqState::vis`).
- `Engine::generate_vision` (Flash): feature LRU by image hash (BOZEN_VISION_CACHE, 32), prefix cache with an
  image-aware key (pads -> hash pseudo-ids) + forced snapshot after the last image.
- Bench: `benchmark --url U --image a.png,b.jpg [--reps 3] [--image-tag-first]`; test images bench/vision_*.

Results (bench/results/2026-11-30-flash-vision.md): repeated image + new text — bozenai TTFT 104/116/736(p50, min 157) ms
vs oMLX 253/163/720 ms, decode 164/167/158 vs 149/132/126 tok/s. Tag-first (text before the image): bozenai 255/327/708 ms
vs oMLX 256/190/173 ms — oMLX's large-image number implies it reuses the image KV even with different leading text
(it appears to move images ahead of the text); bozenai keeps the template order.

**27B vision works** (`qwen35_vision` ViT copy, `qwen35_v` M-RoPE set, `generate_vision`), tower accuracy = MLX
(5.5e-2 vs MLX-bf16 6.3e-2 against fp32). New: 27B prompt-prefix cache (`arch/qwen35/prefix.rs`, text + image-aware keys):
5k-token shared system prompt TTFT 2771 -> 532 ms. 27B images vs oMLX: small 253 vs 316 ms, medium 276 vs 242 ms, large
p50 1715 (min 332) vs 747 ms; decode 96-103 vs 83-92 tok/s. Forced image snapshot is placed before <|vision_end|> (MTP next-token check), and the 27B vision set routes 9..31-row
prefill tails to the tile GEMM: repeated-image TTFT now beats oMLX everywhere (table in bench/results/2026-11-30-flash-vision.md):
Flash 107/119/159 ms vs 253/163/720, 27B 74/88/145 ms vs 316/242/747; decode faster on all.

**Next (old list):** 27B vision (copy ViT kernels -> `qwen35_vision`, M-RoPE set for qwen35 attn_prep, `generate_vision` for Qwen35);
then cold large-image TTFT (ViT attention kernel, measure split encode/prefill); `--concurrency` + images; Inkling2 vision.
