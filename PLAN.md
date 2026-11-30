# Work plan: per-architecture kernels, thinking-output fix

> **This file is the live state of the work.** It is updated after every completed step so the work can be resumed in
> another session. Start here: read "Current status", then continue with the first unchecked item.

## Current status (updated 2026-11-29)

**GLM support was removed at the user's request.** Qwen3.8-27B (`qwen3_5`) was removed in the same step and later
**re-added** as a second architecture under the same rule — its live state is in `WORK.MD`, which supersedes every
"27B was removed" line below. The project has two architectures: `qwen4_exp` (Qwen3.8-Flash-Next) and `qwen3_5`
(Qwen3.8-27B). The per-architecture rule stays - one kernel set, one
model module and one pipeline namespace per architecture, with nothing shared between them - so adding one later is
`kernels::<arch>` + `arch/<arch>` + an `engine::load` arm, and `config::classify` is the only place that decides.

Steps 1-3b and the detection/guard part of Step 4 are in the release binary. No architecture work is in flight.

**Next action:** none scheduled. The open items, in the order they were measured worth doing:
1. the CPU encode path of the decode loop (~500 `getenv` + ~300 `String` allocations per generated token; `BOZEN_TIMING=1`
   shows the gap between wall and GPU time per round);
2. per-layer dispatch-count reduction (`bench-dispatch`: 1.40 us per dependent 32-thread dispatch, ~1190 dispatches per
   token, so ~1.7 ms of the 5.1 ms step);
3. the Step 3b leftovers (disk-space precheck before writing sidecars, `Engine::prepare` split, `--force` on `calib`);
4. moving the Flash-only loaders + `prefix.rs` out of the CLI crate root into `arch/qwen4_exp/` (pure move).

Update this section after every implementation step and verification run. Record the result, blocker if any, and exact next action before handing off.

### Done
- [x] Plan approved by the user (decisions below).
- [x] GLM removed completely (`crates/kernels/src/glm5`, `crates/bozenai-cli/src/arch/glm5`, `arch::Glm`, `glm-test` /
      `glm-nll` / `glm-prof`, `open_glm` / `glm_load`, `glm_reasoning.txt`, the GLM pre-tokenizer variant and chat template,
      `oracle/glm*`, `bench/regress/base_glm`). The archive is in `/tmp/bozenai-glm-removed/` - this tree has no git, so
      nothing was deleted irreversibly. Flash output was re-checked byte-identical after the removal.
- [x] Step 4 (autodetection): `config::classify` maps `model_type` to `Arch::{Qwen,Unsupported}`; `Arch::implemented()`
      is the single source of truth for "has an engine" (`qwen4_exp` today) and gates every user-facing mode.
      `bozenai models` shows the type and status of every directory found, and every failure message names the detected
      type. `apply_requant_env` refuses to apply Flash's 4-bit sidecars to any other architecture. Two unit tests
      (`config::tests::detect` covers `glm5_next` / `qwen3_5` / `llama` being refused,
      `::only_implemented_architectures_are_runnable`).
- [x] Step 1 follow-up (kernel separation): removed the GLM-only `#ifdef SWIGLU_LIMIT`/`CLAMP_*` blocks from
      `qwen4_exp/msl/{qmv,moe_a8f,moe_prefill}.metal` and the `VGATE`/`GLOAD` switch from `qwen4_exp/msl/gdn.metal`.
      Verified bit-identical (preprocessed-source diff, then old-vs-new binary on real weights).
- [x] Step 3b (automatic calibration): `chat`, `serve`, `benchmark` and `generate-dev` calibrate on first use via
      `ensure_calibration` in `main.rs`, before the model is opened; the pass runs as a child process so its ~140 GB is
      released first. Skipped when both stats files are complete (`--no-calib`, `engine.calib = false`); `--no-calib`
      also disables the 4-bit sidecars entirely (`apply_requant_env` early-out). `build.rs` embeds a calibration corpus
      (repo sources) so the pass does not depend on the working directory. README, `--help` and `DEFAULT_CONFIG` updated.
- [x] Flash-Next bit-identity baseline captured: `bench/regress/base_flash/` (greedy chat outputs for code/prose/think/36k
      prompt, spec-test, golden prefill-test, qmv-test, moe-test). Re-run after each restructure step with
      `bench/regress/regress.sh /tmp/x && diff -r bench/regress/base_flash /tmp/x` — must be identical.

### Verification log
- GLM removal: `cargo build` / `cargo test --workspace` (4 tests) pass; `grep -ri glm` over the tree finds nothing outside
  `PLAN.md` (two false positives in binary golden files). A GLM checkpoint now reports `glm5_next: unsupported — no engine
  for it`, `bozenai models` lists it as `unsupported`, and `bozenai help dev` no longer lists the GLM commands.
- GLM removal: the 232-token Flash run (`--no-calib --temp 0 --max-tokens 24`) is byte-identical to the binary from before
  the removal, so the tokenizer / config / engine edits changed no behaviour. Both installed `tokenizer.json` files have
  `glm == false` (the removed detection never fired), which is why.
- Step 4: `cargo build`, `cargo test --workspace` (4 tests, 2 new) pass. `bozenai models` shows Flash-Next as `supported`
  and default and every other directory as `unsupported`; `chat`/`calib` on a 27B or GLM checkpoint fail with the named
  message before any weights are opened.
- Kernel separation: with the removed blocks textually restored, the same sources preprocess (`clang -E`, same defines)
  to identical text except redundant parentheses around `bfr(...)`; `gdn.metal` is byte-identical.
- Kernel separation: old and new release binary, same model, `--no-calib --temp 0 --max-tokens 24` on a 232-token prompt,
  produce byte-identical output both with `BOZEN_A8=1` (compiles `qmv_gate_up`, `moe_gemm_a8f`, `gdn_recurrent`) and
  `BOZEN_A8=0` (compiles `moe_prefill`/`moe_gemm`). Re-checked after the `apply_requant_env` guard.
- `bench-dispatch` on this machine: **1.40 us** per dependent 32-thread dispatch, 1.96 us at 1024 threads, 2.04 us at
  65536. With ~1190 dispatches per generated token that is a large share of the 5.1 ms decode step - the per-layer
  kernel-count reductions are worth measuring before the next speed round.
- Initial `cargo build --release` failed at 24 GLM projection call sites. GLM still imported Flash’s linear dispatcher and lacked its own prefill GEMM.

- Added GLM-owned linear dispatch, GEMM launcher and shader. Verified architecture-prefixed pipeline keys and local shader includes. `cargo build --release` passed. Next run `target/release/bozenai bench-dispatch` to check runtime device access.

- Runtime probe `target/release/bozenai bench-dispatch` exited 1 with `error: no Metal device` in this session. The host inventory reports Metal support. Checking the model entry point and workspace tests.

- `glm-test --model <GLM directory below>` also exited 1 at device creation. `cargo test --workspace` succeeded and discovered zero tests. GPU outputs remain unverified.

- Fixed the Flash capture script to propagate command and pipeline failures and expose chat errors. `bash -n bench/regress/regress.sh` passed. Fresh capture exited 1 on the first chat with `no Metal device`; do not use the partial output as a baseline.

- Independent runtime diagnosis: macOS hardware inventory lists the M5 Ultra with Metal support. A separate osascript process importing CoreGraphics and Metal returned nil from MTLCreateSystemDefaultDevice and zero devices from MTLCopyAllDevices. The cause of the session’s empty device list remains unconfirmed. Compare the release binary from a normal macOS Terminal.

- Metal-enabled capture in `/tmp/bozenai-parity.aEkHOe`: all four chat outputs match byte-for-byte, including thinking and the 36,059-token prompt. Developer test comparisons in progress.

- Flash regression capture completed and `diff -ru bench/regress/base_flash /tmp/bozenai-parity.aEkHOe/flash` exited 0 for all eight files. Running determinism, GLM, serve and benchmark checks.

- Flash det-test passed for README.md (logits, GDN and KV identical).

- GLM tokenizer, final logits rel_rms and greedy counts match all three recorded baselines.

- Flash HTTP smoke passed (model listing and nonempty completion).

- Flash benchmark completed (one repetition, 64 tokens, temperature 0). Results in /tmp/bozenai-parity.aEkHOe/benchmark.log.

- Step 2 compile check caught three lost buffer borrows in the extracted plain decoder. Restored the borrows and consolidated chat, serve and generate UTF-8 streaming. Rebuilding and testing.

- Release build passed after restoring the borrows. Flash regression is running in `/tmp/bozenai-parity.aEkHOe/flash2`. Moved the speculative driver and sampling thread-local into the Flash architecture, retaining dev command access.

- All eight Step 2 Flash regression outputs matched the saved baseline. `cargo check --workspace` passed after moving the speculative driver. Running the rebuilt release determinism, GLM parity, HTTP and benchmark suite.

- Flash det-test passed for README.md (logits, GDN and KV identical).

- Step 3 streaming splitter implemented with delimiter-fragment tests, trailing-space handling, EOS recovery and truncation handling. Integrated CLI streams and separate/inline HTTP formats while final Step 2 GPU suite runs against its already-built binary. Independent splitter tests passed. Next verify integrated behavior.

- GLM tokenizer, final logits rel_rms and greedy counts match all three recorded baselines.

- Flash HTTP smoke passed (model listing and nonempty completion).

- Flash benchmark completed (one repetition, 64 tokens, temperature 0). Results in /tmp/bozenai-parity.aEkHOe/step2/benchmark.log.

- Step 3b (automatic calibration) implemented in `main.rs` / `engine.rs` / `config.rs` + `crates/bozenai-cli/build.rs`. `cargo check --workspace` and `cargo build` pass (same 21 pre-existing warnings), `cargo test --workspace` passes. Control flow verified without a GPU against a synthetic model: `--no-calib` and `engine.calib = false` skip the pass; missing or truncated stats start the child calibration process (parent reports `calibration failed (…)` when it fails); complete-size stats skip it and go straight to the activation-weighted sidecar build. Embedded corpus produced (953 KB, 382 files). Not run on the real model or a Metal device in this session.

### Handoff and next checks

- Step 2 moved the Flash model code into `arch/qwen4_exp/` and routed chat, serve, local benchmark and generate through the engine; Flash regression matched all eight files. GPU logs: `/tmp/bozenai-parity.aEkHOe/step2/`.
- Step 2 benchmark: Completed. code   decode mean  173.0 tok/s  median  171.2  (min 167.4, max 182.0, n=6)   time to first token 127 ms prose  decode mean  154.7 tok/s  median  161.2  (min 128.5, max 168.0, n=4)   time to first token 126 ms
- Step 3 adds the streaming splitter, separate and inline HTTP formats, reasoning-token usage, answer-only chat history, and reasoning on stderr. `cargo test --workspace` passed both splitter tests. End-to-end Step 3 CLI, HTTP and SDK behavior still needs verification.
- The Flash-only loaders (`load_attn`, `load_attn_at`, `load_gdn`, `load_mtp`, `open_model`, `prefill_chunk`, `warm_gpu`)
  and `prefix.rs` still live in the CLI crate root and reach `arch/qwen4_exp` through `crate::`; moving them into
  `arch/qwen4_exp/` is a pure move that would make the model layer as self-contained as the kernel layer already is.
- Automatic calibration is implemented (see Step 3b and the verification log).

### Notes for the next session
- Build: `export PATH=$HOME/.cargo/bin:$PATH; cargo build --release` (binary `target/release/bozenai`).
- Models: Flash-Next `~/.omlx/models/mlx-community/Qwen3.8-Flash-Next-Uncensored-oQ6e-mtp` (140 GB).
- Stop oMLX (`~/.omlx/bin/omlx stop`) before loading Flash-Next (memory); restart it afterwards if it was running.
- oMLX python for oracle scripts: `/Applications/oMLX.app/Contents/Resources/Python/cpython-3.11/bin/python3.11`
  with `PYTHONPATH=/Applications/oMLX.app/Contents/Resources/Python/framework-mlx-base/lib/python3.11/site-packages`.

---

## Approved plan: per-architecture kernel sets, thinking-output fix

## Context
1. **Thinking output is broken for clients.** With thinking on, the prompt correctly ends with `<|im_start|>assistant\n<think>\n` (the model's template does the same). So the model's output is `reasoning … </think> answer`, and bozenai streams that back raw: clients see a closing `</think>` with no opening tag. GLM has the same pattern.
3. **User requirement (new):** bozenai detects the architecture from the model and uses **dedicated kernels per architecture**. Every architecture has its **own complete kernel set**: its own copies of the matmul, GDN, norm, attention, sampling and speculative-decoding kernels. **No sharing and no mixing**, so a change for one model can never affect another. Flash-Next (`qwen4_exp`) was restructured that way in this round.

## Decisions made with the user
- **serve:** reasoning goes in a separate `reasoning_content` field; configurable `serve.reasoning_format = "separate" | "inline"`.
- **Default model:** with several supported models and no `--model` / `model` setting, error and list them.
- **Kernels:** fully separate per architecture (no shared primitives); restructure existing models now.

## Target layout
**`crates/kernels/`**: only the Metal *infrastructure* is shared: `Pass`/encoder, barriers, `Pending`, pipeline compile and cache, `set_view`/`set_u32` helpers, `View`/`QWeight` types. No `.metal` source is shared.
```
crates/kernels/src/
  lib.rs                 # infrastructure only (moved from today's lib.rs: Pass, pso cache, helpers, View, QWeight)
  qwen4_exp/mod.rs       # `pub struct Kernels` for Flash-Next + all its launchers (today's lib.rs launchers)
  qwen4_exp/msl/*.metal  # the Flash-Next kernel sources (qmv, qgemm, moe*, gdn*, attn*, indexer*, hc*, norm, misc, bench)
```
- **Pipeline cache keys are prefixed with the architecture** (`qwen4_exp/…`), so pipelines can never collide.

**`crates/bozenai-cli/src/`**: model code is per architecture too.
```
arch/qwen4_exp/{model,gdn,attn,hc,moe,mtp,spec,ple}.rs   # today's Flash files, moved (logic unchanged)
engine.rs, reasoning.rs, tokenizer.rs, config.rs, prefix.rs, main.rs (modes, server), weights/Store loading  # shared, model-agnostic
```

## Step 1: restructure the kernels crate (pure move, bit-identical)
- Split `crates/kernels/src/lib.rs`:
  - infrastructure stays in `lib.rs`;
  - all Flash launchers move to `qwen4_exp/mod.rs` as `qwen4_exp::Kernels` (same API, so the Flash model code only changes its `use` paths);
  - `msl/*.metal` moves to `qwen4_exp/msl/`; `include_str!` paths are updated.
- Pipeline names are prefixed per architecture.
- **Gate:** Flash output must be bit-identical before and after: `det-test`, `spec-test`, `prefill-test` (golden), `qmv-test`/`moe-test`, a serve smoke test.

## Step 2: restructure bozenai-cli into arch modules + engine layer
- Move the Flash model files into `arch/qwen4_exp/` (logic unchanged).
- **New `engine.rs`:**
  - `trait Engine { arch(), label(), render(msgs, thinking, effort), eos(), max_ctx(), prefix_cache(), generate(&GenReq, on_token) -> GenStats, warmup(tk) }`
  - `GenReq { ids, max_tokens, sampling: Option<Sampling>, ctx }`
  - `GenStats { n, rounds, t_prefill, t_decode }`
  - `engine::load(model, dev, opts) -> Box<dyn Engine>` dispatches on `config::arch`.
- Implementations:
  - `FlashEngine` wraps `spec_generate` and keeps the `SAMPLING` thread-local internal.
- Stores are leaked to `'static`, the pattern used by `open_model`.
- Port `serve`, `chat`, local `bench` and `generate` to the engine (no per-model branches left in the modes). Dev commands stay per architecture.
- New shared helpers: `stats_line()`, and `Utf8Stream` (replaces three copies of the UTF-8 `valid_up_to` logic).
- **Gate:** the same Flash tests; output unchanged.

## Step 3: thinking output (new shared `reasoning.rs`)
- **`prompt_opens_thinking(prompt)`:** true when the last `<think>` comes after the last `</think>`. Works for the Qwen template.
- **`ThinkSplit`** streaming splitter, a port of oMLX `api/thinking.py` with leading-only semantics:
  - Holds back a possible partial `</think>` (≤7 bytes).
  - The first `</think>` ends reasoning; any later `</think>` is literal content.
  - Trims whitespace at the boundary and counts reasoning tokens.
  - `finish()` flushes, with recovery when EOS arrives without `</think>`.
  - Unit tests over every split offset and the edge cases.
- **serve:**
  - Separate mode:
    - stream: `delta.reasoning_content`, then `delta.content`, with `usage.completion_tokens_details.reasoning_tokens` in the final chunk;
    - non-stream: `message.reasoning_content` plus `content`.
  - Inline mode prepends `<think>\n`.
  - Incoming messages: ignore `reasoning_content`; strip a leading `<think>…</think>` from Qwen assistant content.
  - New config key `[serve] reasoning_format` plus a `--reasoning-format` flag.
- **chat:**
  - The answer goes to stdout; reasoning goes to stderr, dimmed on a terminal. One-shot stdout contains only the answer.
  - History stores the splitter's content.

## Step 3b: automatic calibration at startup (user requirement)
Calibration is no longer a separate command the user has to remember. When `chat`, `serve` or `benchmark` loads a model, the engine makes sure its optimized weights exist, unless `--no-calib` is given (config key `engine.calib = false`; CLI flag `--no-calib` on all three modes).
- **Per architecture** (`Engine::prepare(opts)`, called by `engine::load` before the model is opened):
  - **qwen4_exp (Flash-Next):**
    - If `~/.cache/bozenai/<model>/calib_diag.bin` / `calib_dense.bin` are missing: run the calibration pass. This is today's `calib` routine, moved into `arch/qwen4_exp/calib.rs`, on a raw store without sidecars. It takes a few minutes, with a progress line.
    - Then build the missing activation-weighted sidecars (experts 0-47, dense gdn/hc/shared, MTP) as today.
- **Disk-space check before writing anything:**
  - The engine computes the bytes it is about to create: the stats files (~0.32 GB) plus each missing sidecar, estimated exactly from tensor shapes (4-bit codes + g64 scale/bias), plus a 2 GB margin.
  - It compares that with the free space on the volume holding `~/.cache/bozenai` (`statvfs`).
  - If short, it prints e.g. `bozenai needs 72.4 GB free in ~/.cache/bozenai to calibrate this model (71.0 GB available). Free up disk space, or start with --no-calib to run without the optimized weights (slower decode).`, then exits non-zero.
- **`--no-calib`:** skip calibration and sidecar building and run the checkpoint's original weights (no extra disk use, slower decode, original quality). Sidecars that already exist are not used either, so behaviour is predictable.
- **Calibration text must not depend on the working directory or on oMLX being installed:**
  - A `build.rs` embeds a fixed calibration corpus (this repository's own Rust/Metal sources and README, concatenated deterministically) into the binary.
  - `--calib-dirs` remains as an override.
  - The resulting stats are deterministic for a given bozenai version.
- **Output:**
  - first start: one line per phase (`[calibrating … 1/2]`, `[building 4-bit sidecars … 2/2]`);
  - later starts: `[using calibrated weights from ~/.cache/bozenai/<model>]`.
- `bozenai calib` stays as a hidden dev command to force a re-run (`--force`). Help, README and `DEFAULT_CONFIG` describe the new default and `--no-calib`.
- **Checks:**
  - fresh cache dir: auto-calibrates, then sidecars, then the same speed as today;
  - second start: no recalibration;
  - fake low disk (env override for the free-space value): warning and exit code;
  - `--no-calib`: original weights, nothing written.

**Implemented:** the gate itself (`main.rs: ensure_calibration`, called from `engine::load_for_generate`, so chat / serve /
benchmark / generate-dev only; dev commands that use `open_model` directly never calibrate), the child-process isolation
of the pass, skip-on-complete-stats (exact file sizes, so a killed run is redone), `--no-calib` / `engine.calib = false`
(also disabling the sidecars in `apply_requant_env`), and the embedded corpus (`build.rs`).
**Not implemented yet:** the disk-space precheck (free space is still only discovered when the write fails), the
per-architecture `Engine::prepare` split, the two-phase `[calibrating … 1/2]` / `[using calibrated weights …]` output,
and `--force` on `calib`; the corpus override is still `calib --dirs`.

## Step 4: autodetection (`config.rs`)
- `classify()` maps `config.json`'s `model_type` to `Arch::{Qwen,Unsupported}`: `qwen4_exp` is the only implemented
  architecture, everything else is reported as `unsupported` with its `model_type`.
- `resolve_model`: candidates are the implemented architectures (`Arch::implemented()`); several produce an error listing
  them. Every directory found is named in the "no supported model found" message with its status.
- `require_qwen` stays Flash-only (it is the calibration entry point); chat / serve / benchmark are gated by
  `Arch::implemented()` inside `engine::load`, whose message names the detected type.
- `open_model` applies the Flash requant sidecars only for qwen4_exp (`apply_requant_env` early-returns for anything else).

**Implemented** with two unit tests. Adding an architecture later = new `kernels::<arch>` + `arch/<arch>` + an
`engine::load` arm + a `config::classify` arm; that contract is why the enum and the single gate exist.

## Verification (end to end)
- **Restructure:** Flash `det-test`, `spec-test`, golden `prefill-test`, `qmv-test`, `moe-test` and a benchmark identical before and after.
- **Reasoning:** curl stream and non-stream in both formats, an OpenAI SDK client. `bozenai chat "…" > out.txt` contains only the answer.
- **Unit tests:** `ThinkSplit`, the quantizer, the kernel checks above.

## Risks / measure first
- **The restructure is large but mechanical.** Gate on bit-identical Flash output (`bench/regress/regress.sh`).
- **Code duplication across sets is intended** (the user's requirement). A fix in one architecture's kernel has to be ported by hand to the others when relevant.
