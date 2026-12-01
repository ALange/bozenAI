# Inkling 2 Mini (`inkling2_loop`)

State: **works.** `bozenai chat --model Inkling-2-Mini` runs the real checkpoint and answers correctly: `config::classify` maps the
checkpoint to `Arch::Inkling2` (shape-gated), `bozenai models` lists it, and every mode refuses with `no engine for
it`. The weight formats MLX calls `nvfp4` and `mxfp8` are decoded and bit-checked against MLX
(`crates/weights/src/fp_quant.rs`, `crates/weights/tests/inkling_fp.rs`), and the architecture's kernel set
(`crates/kernels/src/inkling2/`) is complete for a layer pass and verified against CPU references by
`bozenai inkling-test`. The engine is wired: `bozenai chat --model Inkling-2-Mini` loads the 17.5 GB checkpoint and

```
$ bozenai chat --model Inkling-2-Mini --no-think --temp 0 "Reply with one word: what is the capital of France?"
<|message_model|><|content_thinking|>The user asks: ... Capital of France is Paris. ...<|end_message|>
<|message_model|><|content_text|>Paris<|end_message|>
[25 prompt tokens, prefill 1064 ms | 40 tokens at 22.4 tok/s, 1.00 tok/round]
```

Speed work so far (one token per pass, M5 Ultra): 4.2 -> 22.4 tok/s. `slice` -> the three things that mattered:
the message controllers' down-projection ran on 64 threads with 256-byte-strided loads (8 ms per layer; now
coalesced over 1024 threads), the whole token now uses one command buffer instead of 24 commits, and the templated
kernels no longer re-format their 30 KB source on every dispatch. Remaining hot spot: the expert matvecs are ~14 ms
of the 45 ms step (764 MB of expert weights per token at ~55 GB/s effective), then `router`+norm/conv overhead.

Known gaps (2026-11-29; (a)-(c) fixed since, see below): (a) no chunked prefill, so the prompt runs through the decode
path (~4 tok/s overall); (b) `chat` prints the raw role/thinking markers and the model ignores effort `0` (it still
thinks); (c) the experts are SIMT matvecs, so there is no prefill GEMM yet. The full layers' log-tau now scales `q`
as well as the mask, but nothing above the 8192-token floor has been run. Everything below is the layout as it
exists in the checkpoint on disk
(`~/.omlx/models/junafinity/Inkling-2-Mini-Uncensored-MLX-oQ8`), not the published HF layout: oQ already applied the
sanitizer, so the file names are the runtime ones.

Reference implementations used as the oracle (both installed with oMLX 0.8.2):

- `mlx_vlm/models/inkling2/language.py` — the forward pass.
- `omlx/patches/inkling2/{loader.py,oq_layout.py,model.py,kernels.py,dspark.py}` — the oQ layout and the DSpark draft.

Bundled MLX for reference dumps:

```sh
PYTHONPATH=/Applications/oMLX.app/Contents/Resources/Python/framework-mlx-base/lib/python3.11/site-packages \
/Applications/oMLX.app/Contents/Resources/Python/cpython-3.11/bin/python3 oracle/inkling_fp_ref.py <model_dir>
```

## Shape

| | |
|---|---|
| hidden / layers / vocab | 2304 / 24 / 201024 (unpadded 200058, eos 200006) |
| attention | 24 q heads, 8 kv heads, head_dim 128, no RoPE — relative band instead |
| sliding layers | ids `[0,1,2,3,4,6,7,8,9,10,12,13,14,15,16,18,19,20,21,22]`, window 1024 |
| global layers | `5, 11, 17, 23` (log-scaled attention, floor 8192, alpha 0.1) |
| attention residual | one query per sublayer; block boundary every 6 layers (0, 6, 12, 18) |
| short conv | depthwise causal, kernel 4, on attn out / mlp out / (global) k and v |
| MoE | 128 experts, top 8, expert intermediate 1152, `route_scale` 8, sigmoid router + bias |
| loop | core 6..18 run 3 times; 48 layer visits per token |
| quant | trunk 8-bit affine g64 (with per-group bias); experts native nvfp4 (layers 0-19) and mxfp8 (20-23) |
| draft | `mtp.safetensors` — DSpark, 3 layers, block 8, markov rank 256 |

Memory: 17.5 GB weights; KV = 4 global layers x 8 kv x 128 x 2 (K+V) bf16 = 16 KB/token, sliding layers cap at
1024 keys (80 MB total), conv state 4 slots x 3 x 2304 f32 per layer visit.

## Weight layout on disk

Trunk projections are MLX affine (`weight` u32, `scales` bf16, `biases` bf16 = affine with bias, which the existing
`mlx_quant` + `QWeight` path already reads).

| tensor | shape (out x k) | meaning |
|---|---|---|
| `attn.in_proj` (sliding) | 8600 x 2304 | `q 3072 \| k 1024 \| v 1024 \| r 384 \| gate 3072 \| sink 24` |
| `attn.q_proj` (global) | 6552 x 2304 | `q 3072 \| r 384 \| gate 3072 \| sink 24` |
| `attn.k_proj`, `attn.v_proj` (global) | 1056 x 2304 | `k 1024 \| dynamic-conv weight_proj 32` (same for v) |
| `attn.o_proj` | 2304 x 3072 | |
| `attn.k_conv`, `attn.v_conv` (sliding) | 1024 x 4 | depthwise conv weight of the K/V short conv |
| `attn.k_static`, `attn.v_static` (global) | 4 x 1024 | static part of the dynamic K/V conv |
| `attn.q_scale`, `attn.r_scale` | 24 x 128, 24 x 16 | per-head scale applied before the L2 clip |
| `attn.rel_proj` | 16 x 1024 | `d_rel` -> relative-distance table (band extent 1024) |
| `attn_conv`, `mlp_conv` | 2304 x 4 | short conv on the attention / MLP output |
| `attn_input.query` | 1 or 3 x 2304 | attention-residual query (3 rows on global layers, 1 on sliding) |
| `mlp_input.query`, `final_input.query` | 1 x 2304 | |
| `mlp.router_weight`, `mlp.router_bias` | 128 x 2304, 128 | f32 |
| `mlp.experts.w13` | 128 x 2304 x codes | out = `gate 1152 \| up 1152` |
| `mlp.experts.w2` | 128 x 2304 x codes | k = 1152 |
| `loop_down` | 4 x 2 x 2304 x 64 | message controller down-projection per slot (attn, k, v, mlp) |
| `loop_gain_forget` | 4 x 64 x 4608 | `[gain^T \| forget^T]` per slot |
| `loop_message.query` | 4 x 2304 | message-bank query per core layer |
| `lm_head`, `model.embed` | 201024 x 2304 | 8-bit affine with bias |
| `mtp.safetensors` | — | DSpark draft: dense 3 layers + markov head + `mask_embed`, `fuse_weight`, `dflare_norm` |

Expert formats:

- **nvfp4**: `weight` = E2M1 nibbles, `scales` = one E4M3 byte per 16 values, `global_scale` = f32 per expert.
  `value = e2m1(code) * e4m3(scale) * global_scale / (448 * 6)`.
- **mxfp8**: `weight` = one E4M3 byte per value, `scales` = one E8M0 byte per 32 values, no global scale.
  `value = e4m3(code) * e8m0(scale)`.

Both are bit-identical to MLX's `dequantize` (test above). Trunk weights need nothing new.

## Forward per layer visit

```
mixed   = attention_input(blocks, x)                          # sliding: 1 row, global: 3 rows
q       = q_proj(mixed[0]) ; r = r_proj(mixed[min(1, n-1)])   # global: k/v come from mixed[1], mixed[2] with
k, v    = k_proj/v_proj(...)                                  #   q_input_norm / k_input_norm / v_input_norm;
k, v    = short_conv(k), short_conv(v)                        #   sliding: one norm, depthwise conv on K/V
q, k, v, r = l2_clip(q * q_scale, thr) / l2_clip(k, thr) / rms_norm(v) / l2_clip(r * r_scale, thr)
attn    = softmax(q k^T * hd^-0.5 + rel_band + sink) v        # rel_band: r @ rel_proj over backward distance
out     = o_proj(attn) * sigmoid(gate)
res     = short_conv_attn(out) + (x unless this is a block boundary)
if boundary (idx % 6 == 0): blocks.append(x)
hidden  = mlp_input(blocks, res)                              # attention residual
hidden  = MoE(norm(hidden))
y       = short_conv_mlp(hidden) + res
```

Details that decide correctness:

- `l2_clip(x, t) = x * min(t / (|x| + 1e-6), 1)`; `v` is `rms_norm(v, no gamma)`.
- Banded mask: for backward distance `d` < `rel_extent`, value `sum_j r[h,j] * rel_proj[j,d]`; `d < 0` and
  `d >= sliding` are `-1e30`; `d >= rel_extent` is 0. On global layers the query and `r` are both multiplied by
  `tau = 1 + 0.1 * ln(max(qpos / 8192, 1))` and the mask by `tau`.
- Sink: `sink_proj(x)` gives one logit per head, appended as an extra column whose K/V is zero.
- Short conv is `(conv(state + x) + x) / sqrt(kernel + 1)`, fp32; then the residual is added. Global k/v convs are
  dynamic: `weights = static + weight_proj(input).reshape(heads, 1, kernel)`, divisor `sqrt(2k+1)`.
- Attention residual: `keys = rms_norm(states)`, `scores = keys @ query^T * H^-0.5`, `out = softmax(scores) @ keys`
  (`normalize_values = true`).
- MoE: `scores = sigmoid(x @ router_weight^T)`, top-8 by `scores + router_bias`, `w = scores[top8] / sum * 8`.
  Expert activation: `tanh(g/4)*4*sigmoid(g) * tanh(u/25)*25`, combine in f32.
- Loop: at the second and third entry to layer 6, restore `x` and `blocks` to the prelude snapshot and build
  `bank = rms_norm(completed core blocks after the prelude + the last x)`; per layer visit
  `messages = softmax(query @ bank^T * H^-0.5) @ bank` (4 rows), applied by the message controllers:
  `out = (1 - tanh(down(x,msg) @ forget)) * x + tanh(down(x,msg) @ gain) * msg`.
- Final: `h = final_input(blocks, x)`, `norm(h)`, `lm_head`, `logits = tanh(logits / 30) * 30`, truncated to 200058.

## Cross-check against oMLX

Same prompt, greedy, same thinking effort (0.9 — `BOZEN_INKLING_EFFORT` pins the number, oMLX's default), oMLX served
from `~/.omlx/bin/omlx serve --model-dir ~/.omlx/models --port 8123`:

```
oMLX    "The user asks: "Reply with one word: what is the capital of France?" Need answer one word.
         Capital of France is Paris. Need final exactly one word. Ensure no extra punctuation? One word: Paris. Need final only."
bozenai "The user asks: "Reply with one word: what is the capital of France?" Need answer one word.
         Capital of France is Paris. Need final only one word. Ensure no extra. We can answer "Paris". ..."
```

Identical up to `Need final `, then a different continuation — the numerics are close enough that a near-tie in the
logits picks differently, which is expected from the rounding-order differences listed under "known gaps". Both answer
`Paris`. Token-identical output would need MLX's exact rounding order in the conv, the softcapped SwiGLU (the
reference applies the nvfp4 tensor scale after a bf16 matvec) and the fp32 logits.

Dev knobs for this architecture: `BOZEN_TIMING=1` (GPU ms per forward), `BOZEN_INKLING_VISITS=n` (stop after n
visits), `BOZEN_INKLING_SKIP=moe,attn,router` (stage bisect), `BOZEN_INKLING_EFFORT=<n>`.

## Kernel set (`crates/kernels/src/inkling2/`)

`bozenai inkling-test` runs every one of these on random inputs and compares against a CPU reference written from
the formulas above; all pass (most bit-exact, the rest within one bf16 rounding boundary). The `.metal` sources are
`msl/inkling.metal` plus this architecture's own copy of the parameterized affine `qmv` (`msl/qmv.metal`).

| launcher | kernel | notes |
|---|---|---|
| `qmv` | `qmv` | 8-bit affine g64 with per-group bias (the trunk). Same shape rule as the other archs. |
| `l2_clip` | `l2_clip` | q / k / r prep; `HAS_SCALE` adds the per-head `q_scale` / `r_scale` |
| `rms_ng` | `rms_ng` | value norm without gamma |
| `sconv` | `sconv` | depthwise causal k=4, fp32 state, `(conv+x)/sqrt(5)`, optional residual, writes the next state |
| `sconv_dyn` | `sconv_dyn` | dynamic K/V conv of the global layers (`static + weight_proj(x)`, `sqrt(9)`) |
| `band_proj` | `band_proj` | `r @ rel_proj` into the 1024-wide relative table (per chunk, not per key) |
| `band_mask` | `band_mask` | additive mask: band, causal, sliding cap, 0 outside the band; sink column; `TAU` for global layers |
| `attn` | `attn` | GQA + additive mask + sink. One simdgroup per (head, row); online softmax, no barriers |
| `attn_res` | `attn_res` | attention-residual mixer over the completed blocks + the partial |
| `router` | `router` | sigmoid scores, top-k by `score + bias`, renormalized x `route_scale` |
| `moe_act` | `moe_act` | gate+up+softcapped SwiGLU straight from nvfp4 / mxfp8 codes, interleaved w13 rows |
| `moe_down` | `moe_down` | expert down projection from nvfp4 / mxfp8 codes |
| `moe_combine` | `moe_combine` | fp32 weighted sum of the top-k routes |
| `msg_bank` | `msg_bank` | loop message bank: 4 messages per core layer by softmax over the block bank |
| `loop_ctl` | `loop_ctl` | message controller: `(1-tanh(forget))*x + tanh(gain)*msg` |
| `softcap_slice` | `softcap_slice` | `tanh(x/30)*30` over the unpadded vocabulary |

Known gaps in this set: the expert kernels are SIMT matvecs (decode-shaped, `pairs = rows x top-k`); a prefill
GEMM and split-K decode are the speed work, not the correctness work. `softcap_slice` reads bf16 logits where the
reference keeps the lm_head product in fp32, so the last rounding differs by up to one bf16 ulp.

## Order of work

1. **weights**: nvfp4/mxfp8 decoders — done, bit-exact against MLX.
2. **detection**: `Arch::Inkling2` + shape gate — done.
3. **kernels**: the table above — done, `bozenai inkling-test` green.

Bugs this port hit, for the next architecture: (i) the checkpoint stores its U32 tensors at byte offset `base+2`, so
every `uint*` weight read must go through the byte stream (`qmv`'s `set_wview` shift, or `uchar*` addressing) —
`embed8` and the expert kernels were silently reading shifted codes; (ii) `rel_proj` is **bf16**, not f32; (iii) the
reference rounds a depthwise conv's sum to the weight dtype *before* adding the skip; (iv) a 128-thread reduction
kernel must not sum 32 partials when only 4 simdgroups are live — use 1024 threads.
4. **model module** (`arch/inkling2/`) — *done*: loader, 48-visit loop with prelude/bank/messages, per-visit KV and
   conv state, one token per forward pass. `bozenai inkling-load` spot-checks the real weights (projection + row
   slice, router, MoE combine, embedding, short conv, band/sink mask, attention output): layer table, 48-visit schedule, per-visit KV + 4 conv
   slots, and every tensor resolved against the real checkpoint (`bozenai inkling-load`):
   `20 sliding + 4 global attention layers; experts: 20 nvfp4, 4 mxfp8; 12 loop layers`, layer 0 without an
   attention-residual query — exactly the reference. *Remaining*: the forward pass. It needs one kernel-interface
   change (`attn_res` / `msg_bank` / `loop_ctl` take `b0..b2` + `partial` instead of a single state array) and then
   the per-visit encoder described in `arch/inkling2/mod.rs`.
5. **end to end**: tokenizer + chat template (201024 vocab, same Qwen BPE family; check the pre-tokenizer letter
   class and the tool/think format), generation loop, then a greedy comparison against oMLX on a fixed prompt set.
6. **speed**: chunked prefill (multi-row forward: `attn_res`/`msg_bank`/`loop_ctl` need a row dimension), a prefill
   GEMM for the experts, a wider expert matvec, then the DSpark draft
   (`mtp.safetensors`: 3 dense layers with `*_ctx` projections, markov head, block 8).

Verification follows the existing rule: per-kernel goldens (done), then per-layer rel_rms against an MLX dump,
then greedy ids identical to oMLX, then `bench/regress` baselines before any restructuring.


## Speed session (2026-11-30)

Decode step 44 ms -> 19.5 ms GPU (wall 22.4 -> 47.5 tok/s), output coherent (greedy text matches the old kernels up to a
near-tie). Cost probe: `BOZEN_INK_DUP=<launcher>` dispatches a kernel twice (the delta is its true cost; stage skips are
confounded because expert routing - and so memory traffic - depends on the skipped data). Fixes, each with a v1 switch:
- router: serial top-k on one thread -> logits over 32 threadgroups + one-simdgroup top-k (`router_logits`/`router_topk2`,
  BOZEN_INK_ROUTER_V1=1): 3.9 ms -> ~0.
- loop controller: one 1024-thread threadgroup over 2.36 MB f32 per call (96 calls) -> two phases over 36 + 9 threadgroups
  (`loop_hid`/`loop_out`, BOZEN_INK_LOOP_V1=1): 12.2 ms -> ~1 ms.
- decode attention: walked every cached key (also past the 1024 window) with a materialized 24 x (S+1) mask ->
  `attn_dec2` (band / window / tau / sink inline, 8 simdgroups per head, key splits + combine; BOZEN_INK_ATTN_V1=1).
- experts: simdgroup per output row, aligned-word code loads (expert tensors start at ANY byte offset - 2-byte loads
  broke real weights while the aligned random-input test passed), bit-built E2M1/E4M3/E8M0 (`moe_act2`/`moe_down2`,
  BOZEN_INK_MOE_V1=1, INK_SGR rows per simdgroup).
- attention-residual mixer: single pass, one reduction (`attn_res2`, BOZEN_INK_ATTNRES_V1=1) - cost was not here.
Remaining per-token costs (dup probe): trunk qmv 2.8 ms (6 in_proj slices -> fuse), experts 3.8 ms (~480 GB/s), attn_res
1.4, rmsnorm_f32 0.9, attn 0.8, sconv 0.7, msg_bank 0.5, + ~1600 serial dispatches.

vs oMLX (isolated, `benchmark --url --ctx ""`, sampled): oMLX code 132 / prose 120 tok/s (DSpark speculation), TTFT
~180 ms. bozenai 47.5 tok/s single-token, prompt prefilled token by token (~20 ms per prompt token).
Next, in order: (1) multi-row forward (chunked prefill; rows dimension in attn_res / msg_bank / loop_ctl / attention /
convs) - fixes TTFT and is the verify pass for (2) DSpark drafts (mtp.safetensors, block 8, markov head); (3) fused
in_proj + concurrent levels; (4) serve warm-up without the 12k-token prompt for this architecture (token-by-token prefill
makes `serve` start take minutes).

## How oMLX gets 120-132 tok/s on this model (read 2026-11-30)

Settings (`~/.omlx/model_settings.json`): `mtp_enabled: true`, `mtp_adaptive_max_depth: 5`, `dflash_enabled: false`,
`loopcd_enabled: false`, temperature 1.0, thinking on. Source: `oMLX.app/.../omlx/patches/inkling2/{dspark,model,kernels,
verify_experts,verify_attention,expert_mma,fused}.py` + `omlx/speculative/dflash/drafter.py`.

1. **DSpark block drafter** (`mtp.safetensors`, `mtp_config`): 3 dense layers (hidden 2304, 24/8 heads x 128, SiLU MLP
   9216, RoPE theta 1e6, layers 0 and 2 sliding 1024), projections re-quantized to 8-bit g64 at load. ONE forward per cycle
   over [anchor token + 7 mask positions] (mask rows use the trained `mask_embed`), attention bidirectional inside the
   block and over a per-request context ring (newest 1023 positions, RoPE applied when written). Context = the target's
   "taps": the partial block sums entering visits 5, 23, 41 and the final-norm output (visit 48), concatenated [4 x H];
   each draft layer mixes them with softmax(`fuse_weight`[layer]) -> rms_norm(`dflare_norm`) -> `k_proj_ctx` /
   `v_proj_ctx` (context keys get their own `k_norm_ctx`). Logits = target `lm_head(norm(h))` for the 7 mask rows.
2. **RNN Markov head** on top, sequential over the 7 positions: state [256], input = [state, markov_w1[prev token],
   draft hidden row, mixed newest context row (alpha = last fuse row)] -> `rnn_proj` -> GRU-like update; logit bias =
   latent @ (lm_head . hidden_out)^T + lm_head . bias, the [V, 256] fold precomputed once at load (~100 MB bf16). Then
   softcap 30 and the unpadded-vocab mask. Proposals are sampled from these (draft q kept for exact rejection sampling).
3. **Verify** = the target's multi-row forward over 1 + depth rows (depth chosen per request by the Lightning-MTP
   controller, max 5): compiled stages for <= 16 rows (`_COMPILED_MAX_TOKENS`), expert-ordered verify gemv
   (`verify_experts`: weights of an expert read once for all its rows), multi-row attention (`verify_attention`), conv
   states re-cut on partial rollback (`_omlx_verify_xp`: the padded conv windows of the verify rows are kept).
   Context copy (prompt lookup) can replace a drafted block. Logged: ~1.6-2.1 tok/cycle, 44-57 % per-draft accept,
   backbone 13-20 ms per cycle.
4. Decode-step pieces: fused `attn_res_fused`, bf16 transposed loop-message packs (`loop_message_down_bf16`), `qkv_post`
   (clip + scale + norm + tau fused), split-K banded decode attention, simdgroup router, conv fused with the MoE sum.

## Plan (bozenai, own kernels)

1. Multi-row target forward (t <= 16): rows in attn_res2 / loop_hid+out / msg_bank / router / attn (causal inside the
   block) / sconv(+per-row state snapshots for rollback); KV length rollback. Also gives chunked prefill (TTFT).
2. Tap capture during the forward (4 x H per position into a per-request ring buffer).
3. DSpark drafter (Rust + Inkling kernels): context projection of new committed taps, block forward (8 rows, 8-bit qmv
   at m=8, small bidirectional attention over ring + block), lm_head over 7 rows, Markov head (fold at load).
4. GPU-side acceptance (greedy match / Leviathan with the draft q), adaptive depth by measured cost per row count.
5. Step speed: fused in_proj qmv, concurrent levels, `qkv_post`-style fusion.

## Multi-row forward + step work (2026-11-30, cont.)
- `Model::forward_rows(tokens)` (1..=16 rows, one command buffer): row-aware kernels (`attn_res2` rows = also the message
  bank, `loop_hid/out` rows, `router_logits/topk2` rows, `attn_dec2` rows with per-row causal limit + in-kernel log-tau,
  conv state via per-slot temps), qmv > 8 rows in balanced <= 8-row chunks, expert-ordered MoE for >= 6 rows
  (`moe_plan` + `moe_act_e` / `moe_down_e`: an expert's weights decoded once for all its rows; output identical).
  Prompt prefill runs in 16-row chunks (BOZEN_INK_CHUNK; BOZEN_INK_FWD_V1=1 = old token-by-token path).
- FIXED (pre-existing): `l2_clip` applied head 0's `q_scale` / `rel_scale` to every head (the scales are [24][d]).
- Fast-math `tanh` overflowed to NaN for large arguments (activation cap, loop gates): `precise::tanh`.
- Each visit is encoded in concurrent levels (`p.concurrent("ink")`, explicit barriers; BOZEN_SERIAL=ink = serial):
  20.0 -> 16.3 ms GPU per token, identical output. Multi-dispatch launchers barrier internally.
- Numbers: decode 56 tok/s wall (16.3 ms GPU + ~1.6 ms CPU), 26-token prompt prefill 95 ms (was 851), 16-row pass
  63.8 ms (4 ms per prompt token), 2 rows 23.6 / 4 rows 30.3 / 8 rows 42.5 ms.
- serve warm-up: short prompt for this architecture.
Next: DSpark drafter + verify loop (the multi-row pass is the verify pass; conv-state per-row snapshots for rollback).

## Decode: DSpark speculation + kernel latency work (2026-12-01)
Single-token GPU step 16.3 -> 8.45 ms; 4-row verify 30 -> 13.9 ms. What moved it (each checked at 1 and 4..8 rows):
- Loop controller v3 (`loop_hid3` 48 groups + `loop_out3` 72 groups, loads unrolled): 3.0 -> 0.8 ms per token.
- Routed experts v4: experts (and since then every packed weight) copied to 16-byte aligned buffers at load
  (`align_tensors`, ~1.2 s, `BOZEN_INK_ALIGN_EXPERTS=1` = experts only); one uint4 per lane, codes decoded two at a
  time through half bit patterns (e2m1 -> 2^-14 scaled, e4m3 -> 2^-8 scaled, exact). Per-pair kernels beat the
  expert-ordered ones at every row count now (88 % of a verify block's experts are distinct anyway): `moe_rows` off.
- Latency-bound small kernels (dependent loads per thread): router logits (1 threadgroup per expert, row in
  registers; MLP RMSNorm fused: `router_norm3`), attention-residual mixer (`attn_res3`, 576 threads, one load round),
  attention splits of 64 keys, gate fused into the attention combine, MoE combine fused into the MLP conv,
  `kv_prep` (K/V conv + clip/norm + cache append, snapshots) + `qr_prep` (q clip, r clip + band) = one level.
  Top-k inside the expert kernel was slower with several rows (every simdgroup redoes it): kept separate.
- 8-bit qmv: one simdgroup per output row (nsg 1), aligned uint4 code loads + vector activation loads.
- Probes: BOZEN_INKLING_SKIP=proj,moe,lm,loop,clip,attn,res,conv,router,norm,gate,comb; BOZEN_INK_PAD=n (empty
  level cost: 2.2 us); BOZEN_INK_DUP (serial); BOZEN_INK_DUMP (KV/conv state dump for path comparisons).
DSpark (`arch/inkling2/dspark.rs`): taps captured in `forward_rows` (visits 5/23/41 + final norm), context ring per
layer (1024 slots, RoPE at write, newest 1023 attended), block forward 8 rows (8-bit draft layers), Markov head with
the fold over a 65536-token draft vocabulary (frequency ranking cached as ink_draft_rank_v1.bin), greedy picks or
sampled picks (per-threadgroup top-k candidates + radix select + exact q recorded); verify = multi-row forward + GPU
argmax / top-k; Leviathan acceptance on the CPU; rollback = KV lengths + conv-state snapshots per row. The draft and
the verify are two command buffers, the verify encoded while the draft runs (CPU gap ~0.4 ms per cycle). Depth chosen
per cycle from per-position acceptance EMAs and a measured cycle-time table (BOZEN_INK_DEPTH fixes it, max 5).
Draft ~1.3 ms + 0.15 ms per step.
Isolated oMLX vs bozenai, same benchmark (temperature 1, top_p 0.95, top_k 20, thinking off):
  generation  code 134.4 / prose 114.3 (oMLX)  vs  143.1 / 124.6 tok/s (bozenai); TTFT 157 vs 105 ms
  long ctx decode 16K: oMLX 110 / 111, bozenai 135 / 114; 64K: oMLX 98 / 99, bozenai 108 / 90 (prose behind)
  PREFILL: oMLX 5600 tok/s at 16K, bozenai ~390 (16-row matvec chunks) -> next: GEMM prefill (NAX / MMA kernels,
  grouped expert GEMM, large chunks, lm_head only for the last row).

## Prefill on the tensor units (2026-12-01)
Prompt chunks of up to 2048 rows (`ik::PREFILL_ROWS`, scratch sized for it, logits / lm_head for the last row only):
- trunk projections `ink_qgemm` (8-bit affine, dequant tile -> matmul2d, N tail); routed experts as grouped GEMMs
  (`ink_moe_plan` one-threadgroup counting sort -> gather -> `ink_moe_gemm` gate/up -> SwiGLU -> down -> scatter to
  (row, slot) order for the fused combine-conv); nvfp4 / mxfp8 tiles decode exactly to bf16 (block scale folded in,
  nvfp4 global scale on the accumulator);
- `ink_attn_flash`: S = QK^T and O = PV on matmul2d with strided tensors over [pos][head][128]; band, log-tau, sliding
  window, causal mask in the score tile; sink + output gate in the epilogue (P bf16 as mlx's prefill);
- parallel per-row kernels: `kv_post` + `qr_prep`, loop controller `loop_hid4 / loop_red / loop_out4` (weights in
  registers over 16 rows), router fallback (rmsnorm + logits + top-k).
- Accuracy: KV / conv state after a 4.5K-token prefill is as close to token-by-token decoding as the 16-row path is
  (both ~3e-2 at visit 12, ~0.18 in the deepest looped visits on prose; repetitive prompts amplify more): the model
  amplifies bf16-level differences with depth; no path-specific error.
- 2048-row chunk at 16K context: ~510 ms (MoE GEMMs ~245, loop ~60, small kernels ~60, attention ~76, trunk ~60).
Decode at long context: `attn_dec3` (one threadgroup per (kv head, split) serves 3 query heads x all rows from one
key read; up to 512 splits of 128 keys) above 4096 keys (BOZEN_INK_ATTN3_MIN); v2 below (more parallel, cache-served).
Remaining vs oMLX: prefill at 16K-64K (~0.65x: expert GEMMs at ~45 TFLOPS -> register-fragment tiles like qwen35's
qmm_tgp so dequant and MMA overlap; gather/act/scatter fusion), prose decode at 64K (-7 %).
Results: bench/results/2026-12-01-inkling2.md.

## Prefill, round 2 (2026-12-01): 2048-row chunk at 16K 658 -> 345 ms
- Routed experts: register-fragment grouped kernel `ink_moe_tgp` (qwen35 qmm_tgp design: 64x64x64 tiles, 2x2
  simdgroups, ~9 KB threadgroup memory, next K step's codes prefetched into registers), nvfp4 decoded two values at a
  time through half bit patterns (fp32 scale), SwiGLU in the gate/up epilogue (lane owns whole gate/up column pairs),
  scatter to (row, slot) in the down epilogue, gate/up A fragments read straight from the token rows via the plan's
  list (no gather). Plan: one-threadgroup counting sort. BOZEN_INK_MOE_BIGTILE=1 / BOZEN_INK_MOE_NOEPI=1 = older paths.
- Trunk GEMM: the same kernel's MODE 2 (8-bit affine, N tail) (BOZEN_INK_QGEMM_BIG=1 = matmul2d tile).
- Loop controllers and router logits on f32 simdgroup matrices (exact f32 math; router input = bf16 rows widened).
- Flash attention `ink_fa`: register-resident (4 simdgroups x 16 rows x 128 dims, S/P in fragments, log2-domain
  softmax with tau and scale folded, O rescale skipped when no row max moved, V prefetch, band only for blocks within
  EXT). BOZEN_INK_FLASH_V1=1 = matmul2d tile version.
- Chunks: separate MoE combine (the fused combine-conv recomputes the sum per tap).
Long-context decode: attn_dec3 with 256-key splits (attn_dec4 lane-per-key variant was slower: uncoalesced K).

## Usability fixes (2026-12-01)
- Replies are parsed per the checkpoint's `response_template` (`reasoning::ChannelSplit`): `<|content_thinking|>`
  messages -> reasoning (`reasoning_content` in serve, dimmed stderr in chat), `content_text` / tool-error / tool-text
  (and raw tool JSON / XML) -> content; markers never reach the output; `--reasoning-format inline` wraps the thinking
  in `<think>`. The model still writes a short thinking message at effort 0 (its trained behaviour; oMLX renders the
  template's default effort 0.9 because the template does not read enable_thinking).
- `reasoning_effort` per request (none / minimal / low / medium / high / xhigh / max; top level or in
  chat_template_kwargs) and `--effort high`; `high` = 0.9 (the template default).
- Tokenizer: the checkpoint uses the o200k pre-tokenizer (case-aware words with attached contractions, 1-3 digit
  numbers, `[\r\n/]*` after symbol runs) and `ignore_merges` (a piece that is a vocabulary entry is emitted whole).
  Both implemented (`pretokenize_o200k`, selected from tokenizer.json); 91/91 mixed code / prose / multilingual / emoji /
  edge-case segments now give ids identical to HF `tokenizers` (before: 53/91 - every multi-digit number differed).

## Vision + prefix cache (2026-12-01)
- Tower `arch/inkling2/vit.rs` on its own kernel set `kernels::inkling2_vision` (copy of the Qwen3-VL set with 64-dim
  heads, interleaved-pair 2D rotary from a [n][32] angle table, layer scale in the bias epilogue, row scatter). Weights:
  `vision_tower.backbone.*` (ln_pre / ln_1 / ln_2 / ls_*.gamma / mlp.c_fc / c_proj), q|k|v fused at load, projector
  `proj_in` / `proj_out` without biases. CLS row first; position grid 32x32 resized like F.interpolate(bilinear,
  align_corners=False) in fp32 on the CPU.
- Preprocessing (`vision::preprocess_inkling`): oMLX's server-level RGB conversion + 2048-px cap, then no resize: pad to
  40-px blocks with -1 (0-255 scale), normalize, one image token per block. Placeholder `<|content_image|><|unused_200054|>`
  (id from processor_config.json + tokenizer.json); the template renders each image as its own message.
- Features replace the image rows after the embedding norm (as mlx_vlm's get_input_embeddings), per prefill chunk.
- Accuracy (`ink-vit-test`, oracle/inkling_vision_ref.py, VREF_F32=1 for the fp32 reference): pixels exact; features
  2.82e-2 from fp32 vs mlx bf16's own 2.83e-2.
- Prefix cache (`arch/inkling2/prefix.rs`, BOZEN_INK_PREFIX_GB, default 8): per-visit KV rows (last 1024 for sliding
  visits), conv windows and the DSpark ring at one boundary per prompt (after the last image message, else the last
  2048 multiple); image placeholders keyed by content hash. Prefill is one shared function for both generation loops.
- Image requests vs isolated oMLX (repeated image, new question; small / medium / large): TTFT 55 / 64 / 84 ms vs
  167 / 208 / 300 ms, decode 148 / 131 / 122 vs 129 / 121 / 117 tok/s.
- Measurement note: the shared oMLX serving users competes for the GPU (single-token step 8.4 -> 13.6 ms while it was
  busy) - stop it for any timing.

## Tool calling + dashboard (2026-12-01)
- Requests: `tools` -> the template's `tool_declare` block (specs {description, name, parameters, type}, sorted keys,
  compact JSON); assistant `tool_calls` (arguments re-serialized with sorted keys) and `reasoning_content` in the
  history; `tool` messages named by `name` or by the `tool_call_id` they answer. The server encodes these into the
  (role, content) list (`TOOLS_ROLE`, `tool:NAME`, `REASON` / `CALL` / `SEP` sentinels) and `inkling2::chat_prompt`
  renders them. A full tool conversation renders byte-identically to transformers' apply_chat_template with the
  checkpoint's chat_template.jinja.
- Replies: `<|message_model|>NAME<|content_invoke_tool_json|>{"name":..,"args":{..}}<|end_message|>` messages are
  collected by the channel splitter and returned as OpenAI `tool_calls` (arguments as a JSON string), streamed as one
  delta, `finish_reason: "tool_calls"`, content null when empty. Round trip checked live (call -> tool result -> answer).
- Dashboard: 27B and Inkling prefix caches publish their usage (entries / bytes / budget) to `/metrics`.

## Concurrency (`serve --concurrency N`, 2026-12-01)
- Own kernel set `inkling2_b` (`crates/kernels/src/inkling2_batch/msl`, selected by `Kernels::new_batch`; the
  single-user pipelines are unchanged). Batch-only differences: KV rows addressed through `kmask` (sliding-window
  visits keep a 2,048-row ring: window 1,024 + a prefill chunk of <= 1,024 rows, and rejected verify rows never reach a
  key the window still needs), `router_norm3` holds up to 64 rows, and the router / loop controller keep their decode
  variants up to 64 rows (`dec_rows`; the prefill variants at 17..48 rows cost up to 20 ms per round: `loop_mma_hid`
  runs one threadgroup per 32 rows).
- `arch/inkling2/batch.rs`: per round, rollbacks + drafter context + drafts of all sequences (pass A), one verify
  forward over the rows of all sequences (pass B: projections, controllers, router, experts and LM head once for all
  rows; `kv_prep` / `qr_prep` / attention partials + combine / short convs per sequence in one level each), exact
  acceptance per sequence on the host. One depth per round from the sequences' acceptance EMAs x a measured
  cost[sequences][depth] table. Experts: per-pair kernels up to 27 rows, grouped GEMMs from 28.
- Drafter (`DSpark::draft_batched` / `context_batched`): the three layers' projections, MLPs and the draft head run once
  over all sequences' 8-row blocks (tensor-unit GEMM above 16 rows); RoPE prep, ring attention and the Markov steps per
  sequence. Draft time at 8 sequences 5.9 -> 2.8 ms.
- Admission prefills straight into the slot (chunks <= 1,024 rows) through the shared prefix cache (ring-aware
  restore / insert); the single-user KV is released when batching is enabled.
- Correctness (`bozenai batch-test --b N [--pad N]`): with the same draft depth and per-sequence drafter, batched
  greedy tokens are bit-identical to single-user decoding at 2 / 4 / 8 sequences (<= 16 rows) and for 5,000-token
  prompts (rings wrapped, 1,024-row chunks on both sides). Otherwise outputs follow single-user decoding until a
  near-tie: the attention split partition and the multi-row kernel variants depend on the verify row count, as
  different draft depths do in single-user decoding.
- Results: [`bench/results/2026-12-01-inkling-concurrency.md`](../bench/results/2026-12-01-inkling-concurrency.md).

## Image requests under `--concurrency` (2026-12-01)
- `InkBatch::admit_vis`: the slot's state gets the image features, the content-keyed prefix-cache key and the boundary
  after the last image (as `generate_vision`); the batch copy of `scatter_rows` places the features during admission.
  Positions are 1-D, so decode rounds need nothing else. With a fixed depth and the per-sequence drafter the batched
  answer to an image prompt is identical to the single-request one.
- Qwen models (same commit): admission prefills on the vision kernel set into the slot (same state layout); the batch
  copies of `attn_prep` / `idx_prep` / `idx_pool` read positions through `mrope_pos` with a per-sequence table (text
  sequences bind an empty table, so text output is bit-identical); 27B batch admission gained the prefix cache.
