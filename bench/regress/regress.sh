#!/bin/bash
# Bit-identity regression capture for the per-architecture restructure. Usage: bench/regress/regress.sh <out_dir>; compare with: diff -r bench/regress/base_flash <out_dir>
set -euo pipefail
OUT="$1"; mkdir -p "$OUT"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
B=./target/release/bozenai
M="${FLASH_MODEL:-$HOME/.omlx/models/mlx-community/Qwen3.8-Flash-Next-Uncensored-oQ6e-mtp}"
$B chat --model "$M" --no-think --temp 0 --max-tokens 200 "Write a Rust implementation of an LRU cache with tests." </dev/null > "$OUT/chat_code.txt"
$B chat --model "$M" --no-think --temp 0 --max-tokens 200 "Describe the history of Krakow in detail." </dev/null > "$OUT/chat_prose.txt"
$B chat --model "$M" --think --temp 0 --max-tokens 120 "What is 17*23?" </dev/null > "$OUT/chat_think.txt"
$B chat --model "$M" --no-think --temp 0 --ctx 65536 --max-tokens 40 --prompt-file "$ROOT/bench/regress/p32k.txt" </dev/null > "$OUT/chat_32k.txt"
$B spec-test "$M" 200 2>&1 | grep -E "identical|prompt" | sed -E 's/decode [0-9.]+ tok\/s//; s/prefill [0-9]+ ms//' > "$OUT/spec_test.txt"
$B prefill-test "$M" oracle/golden/prefill 2>&1 | grep -E "^  (OK|BAD)" > "$OUT/prefill_test.txt"
$B qmv-test "$M" oracle/golden/qmm 2>&1 | grep -E "OK|BAD|max" | sed -n '1,20p' > "$OUT/qmv_test.txt"
$B moe-test "$M" oracle/golden/moe 2>&1 | grep -E "OK|BAD|max" | sed -n '1,20p' > "$OUT/moe_test.txt"
wc -c "$OUT"/*.txt
