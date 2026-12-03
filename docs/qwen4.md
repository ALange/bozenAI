# Qwen4 (dense)

Support for the `qwen4` architecture added to transformers in
[huggingface/transformers#51678](https://github.com/huggingface/transformers/pull/51678): gated-delta-net layers and
QSA-indexed attention layers (every 4th by default) with 4-stream hyper-connections and a **dense SwiGLU MLP**
(no experts, no per-layer n-gram embedding). `qwen4_moe` in the same PR is the Qwen4-Exp layout under a new name and runs
on the existing Qwen4-Exp engine.

No Qwen4 checkpoint is public yet, so nothing here has run on real weights. Correctness is proven against the
transformers implementation on small random models (see Testing).

## What runs

| | |
|---|---|
| `bozenai serve` / `chat` / `generate` | yes: chunked prefill, sparse indexer attention past 2048 tokens, greedy pipelined decode, sampled decode |
| `--concurrency`, prefix cache, images, MTP speculation | not yet (the architecture has its own kernel set in `crates/kernels/src/qwen4`, so each has to be ported to it) |

Free per checkpoint: number and order of layers (`layer_types`), vocabulary size, MLP width (`intermediate_size`, a
multiple of 64), GDN output gate (`output_gate_type`, else `hidden_act`: `sigmoid` or `silu`).

Fixed by the kernels (a checkpoint outside this envelope is refused at load, and `bozenai models` lists every mismatching
field): hidden 2560, 24 query / 2 KV heads of 256, partial rotary 0.25 with theta 1e7, GDN 16 key / 48 value heads of 128,
conv kernel 4, hyper-connections 4 x 320, QSA indexer 4 heads x 128 over blocks of 4 with a 2048-token budget.
`crates/bozenai-cli/src/arch/qwen4/dims.rs` is the single place that states and checks this.

Tensor names follow the MLX layout used by the other architectures (`language_model.model.layers.N.{linear_attn,self_attn,mlp,
attn_hyper_connection,mlp_hyper_connection}.*`, `language_model.lm_head`), norm weights stored as the raw HF `w` (the kernels apply `1 + w`).

## Testing

```
python3.12 -m venv v && v/bin/pip install torch safetensors numpy "git+https://github.com/huggingface/transformers.git@e5f7ee3"
v/bin/python oracle/dump_qwen4_reference.py /tmp/q4tiny [--gate sigmoid] [--ntok 2600] [--vocab 248320]
target/release/bozenai q4-test /tmp/q4tiny /tmp/q4tiny/golden        # Q4_STAGES=1 compares layer 0 stage by stage
```

The script builds a random-weight Qwen4 with the kernels' geometry, quantizes it to 8-bit MLX affine format, runs the
transformers model on the dequantized weights, and dumps per-layer hidden states, logits and a greedy continuation.
Measured on this machine (4 layers: 3 GDN + 1 attention): logits rel. RMS 1.7e-2 (silu gate, 300 tokens: 24/24 greedy tokens
identical), 2.0e-2 (sigmoid gate), 1.9e-2 at 2600 tokens (past the sparse-indexer threshold), 2.5e-2 at the real
248320-token vocabulary; per-layer hidden states within 2e-2. Greedy continuations of random models diverge once two logits
are within bf16 noise (11/24 and 8/24 on the sigmoid-gate runs).

## Chat template and tokenizer

Qwen4 has its own chat template (`arch/qwen4/prompt.rs`, checked against `oracle/qwen4_chat_template.jinja` = the template of llama.cpp
PR #33626 via `oracle/dump_qwen4_chat.py` -> `oracle/qwen4_chat_golden.json`): a system block `Reasoning effort is set to <xhigh|high|low|off>.`
(tools are declared inside it), compact thinking `<think>…</think>answer`, generation prompt `…<think>` (`<think></think>` when off), tool
results as their own `tool` turn, tool calls concatenated without separators. Not reproduced: reordering of tool results by `tool_call_id`
and media placeholders. A request without `reasoning_effort` renders `xhigh` (the server default), not the template's `high`.
`reasoning_effort: "off"` is accepted. The tokenizer falls back to `tokenizer-compat/tokenizer.json` when a checkpoint has no top-level
one, and honours `ignore_merges` (Qwen4's tiktoken-style encoding). The pre-tokenizer letter class (`marks`) for Qwen4 follows qwen4_exp; it is unverified until a real tokenizer is available.
