#!/bin/bash
# Benchmark ONE model on oMLX without other clients poisoning the numbers.
#
#   bench/bench_omlx_isolated.sh <model-dir-name> [bozenai-benchmark args...]
#
# `omlx start` serves every model under ~/.omlx/models on the shared port, so any other client (GUI window, other agent)
# that asks for a different model makes oMLX load it — up to 141 GB of disk/memory traffic in the middle of a run. This
# script stops the shared server, serves only the chosen model from a temp model-dir on a private port, warms it, runs
# the benchmark, audits the server log (model loads, requests served, concurrent-batch events), leaves the shared
# server stopped (OMLX_RESTART=1 restarts it). The private instance uses a one-time API key. Per-model settings (e.g. mtp_enabled) still apply: they are keyed by model id in ~/.omlx/model_settings.json.
#
# Example:
#   bench/bench_omlx_isolated.sh Qwen3.8-27B-Uncensored-MLX --reps 2 --ctx 1024,16384,65536,262144 --gen 200
set -uo pipefail

MODEL="${1:?usage: $0 <model-dir-name> [bozenai benchmark args...]}"; shift || true
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BZ="$ROOT/target/release/bozenai"; [ -x "$BZ" ] || { echo "build first: cargo build --release" >&2; exit 1; }
OMLX="$HOME/.omlx/bin/omlx"
PORT="${BENCH_PORT:-8100}"
# A fresh one-time API key: no other client (GUI, other agents) knows it, so nobody else can use this private instance.
KEY="bench-$(openssl rand -hex 16)"
SRC="$(ls -d "$HOME"/.omlx/models/*/"$MODEL" 2>/dev/null | head -1)"
[ -d "$SRC" ] || { echo "model $MODEL not found under ~/.omlx/models" >&2; exit 1; }
TMP="$(mktemp -d /tmp/omlx-bench.XXXXXX)"
LOG="$TMP/server.log"
SETTINGS_BAK="$TMP/settings.json.bak"

restore() {
  [ -f "$SETTINGS_BAK" ] && cp "$SETTINGS_BAK" "$HOME/.omlx/settings.json"   # `omlx serve` rewrites port/model_dirs
  # the server renames itself to a bare `omlx-server` (no args), so match it by the port it listens on
  for pid in $(lsof -ti "tcp:$PORT" -sTCP:LISTEN 2>/dev/null); do kill "$pid" 2>/dev/null; done
  kill "$(pgrep -f "omlx-server.*--port $PORT" || true)" 2>/dev/null
  pkill -f "omlx serve --model-dir $TMP" 2>/dev/null
  sleep 3
  # The shared server stays DOWN afterwards (so nobody else can use oMLX); OMLX_RESTART=1 brings it back.
  [ "${OMLX_RESTART:-0}" = "1" ] && { "$OMLX" start >/dev/null 2>&1 || true; }
  for pid in $(lsof -ti "tcp:$PORT" -sTCP:LISTEN 2>/dev/null); do kill -9 "$pid" 2>/dev/null; done
  [ "${OMLX_RESTART:-0}" = "1" ] || pkill -f omlx-server 2>/dev/null
  rm -rf "$TMP"
}
trap restore EXIT INT TERM

cp "$HOME/.omlx/settings.json" "$SETTINGS_BAK"
echo "== stopping the shared oMLX server and the oMLX app (so nothing else can use it or trigger a model load)"
"$OMLX" stop >/dev/null 2>&1 || true
osascript -e 'quit app "oMLX"' >/dev/null 2>&1 || true
sleep 3
pkill -f "/Applications/oMLX.app/Contents/MacOS/oMLX" 2>/dev/null
pkill -f omlx-server 2>/dev/null
sleep 2
pgrep -f omlx-server >/dev/null && { echo "!! an oMLX server is still running; refusing to benchmark" >&2; exit 1; }
# OMLX_MAX_CONC=N: the private instance batches up to N concurrent requests (the shared settings.json is restored on exit)
if [ -n "${OMLX_MAX_CONC:-}" ]; then
  python3 - "$OMLX_MAX_CONC" <<'PY'
import json, os, sys
p = os.path.expanduser("~/.omlx/settings.json"); s = json.load(open(p))
s.setdefault("scheduler", {})["max_concurrent_requests"] = int(sys.argv[1])
json.dump(s, open(p, "w"), indent=2)
PY
  echo "== private instance: max_concurrent_requests=$OMLX_MAX_CONC"
fi
mkdir -p "$TMP/models/$MODEL"
for f in "$SRC"/*; do ln -s "$f" "$TMP/models/$MODEL/$(basename "$f")"; done
# Qwen4-35B-A3B (model_type qwen4_moe): the checkpoint keeps its tokenizer in tokenizer-compat/ (its top-level tokenizer_config.json needs
# remote code), so link the compat tokenizer files to the top level. oMLX 0.8.4 only knows the architecture under its Qwen4-Exp name:
# for it, serve a private view whose config.json says qwen4_exp (OMLX_NO_VIEW=1 serves the config as it is, for oMLX >= 0.8.5).
if python3 -c "import json,sys;sys.exit(0 if json.load(open('$SRC/config.json')).get('model_type')=='qwen4_moe' else 1)" 2>/dev/null; then
  if [ -d "$SRC/tokenizer-compat" ] && [ ! -f "$SRC/tokenizer.json" ]; then
    for f in tokenizer.json tokenizer_config.json merges.txt vocab.json chat_template.jinja; do
      [ -f "$SRC/tokenizer-compat/$f" ] && { rm -f "$TMP/models/$MODEL/$f"; ln -s "$SRC/tokenizer-compat/$f" "$TMP/models/$MODEL/$f"; }
    done
  fi
  if [ "${OMLX_NO_VIEW:-0}" != "1" ]; then
    rm -f "$TMP/models/$MODEL/config.json"
    python3 - "$SRC/config.json" "$TMP/models/$MODEL/config.json" <<'PY'
import json, sys
c = json.load(open(sys.argv[1]))
c["model_type"] = "qwen4_exp"; c["architectures"] = ["Qwen4ExpForConditionalGeneration"]
c["text_config"]["model_type"] = "qwen4_exp_text"; c["vision_config"]["model_type"] = "qwen4_exp_vision"
rp = c["text_config"].get("rope_parameters", {})
if "rope_type" in rp: rp["type"] = rp.pop("rope_type")
json.dump(c, open(sys.argv[2], "w"), indent=1)
PY
    echo "== qwen4_moe checkpoint: serving a private qwen4_exp view of it (config.json + tokenizer-compat links)"
  fi
fi
echo "== serving only $MODEL on 127.0.0.1:$PORT"
nohup "$OMLX" serve --model-dir "$TMP/models" --port "$PORT" --api-key "$KEY" --headless >"$LOG" 2>&1 &
for _ in $(seq 1 60); do
  code=$(curl -s -m 3 -o /dev/null -w "%{http_code}" -H "Authorization: Bearer $KEY" "http://127.0.0.1:$PORT/v1/models")
  [ "$code" = "200" ] && break; sleep 3
done
[ "$code" = "200" ] || { echo "isolated server did not start; log:" >&2; tail -20 "$LOG" >&2; exit 1; }
# model discovery can lag the HTTP listener (large multi-shard checkpoints): poll for up to 2 minutes
for _ in $(seq 1 40); do
  LISTED=$(curl -s -H "Authorization: Bearer $KEY" "http://127.0.0.1:$PORT/v1/models" | python3 -c "import json,sys;print(' '.join(m['id'] for m in json.load(sys.stdin)['data']))")
  [ -n "$LISTED" ] && break; sleep 3
done
echo "== models on port $PORT: $LISTED"
# a model marked hidden in oMLX's model settings is served but not listed: accept it when the log shows it is the
# only model discovered
if [ -z "$LISTED" ] && grep -q "Discovered model: $MODEL " "$LOG" && grep -q "Discovered 1 models" "$LOG"; then
  echo "== $MODEL is hidden in oMLX's model list but is the only model discovered"; LISTED="$MODEL"
fi
# hidden models (is_hidden in ~/.omlx/model_settings.json) are not listed and newer oMLX builds do not log discovery:
# the only model in the private model dir answers a direct request
if [ -z "$LISTED" ]; then
  code=$(curl -s -m 900 -o /dev/null -w "%{http_code}" "http://127.0.0.1:$PORT/v1/chat/completions" -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' \
    -d "{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":1}")
  [ "$code" = "200" ] && { echo "== $MODEL is hidden in oMLX's model list but answers on this port (only model in the private dir)"; LISTED="$MODEL"; }
fi
[ "$LISTED" = "$MODEL" ] || { echo "!! expected only $MODEL on this port; discovery log:" >&2; grep -i "discover" "$LOG" | tail -5 >&2; exit 1; }

echo "== loading + warming up"
for _ in 1 2 3; do
  curl -s -m 900 "http://127.0.0.1:$PORT/v1/chat/completions" -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' \
    -d "{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"Say hi.\"}],\"max_tokens\":32,\"temperature\":0.0}" > "$TMP/warm.json"
done
grep -q '"choices"' "$TMP/warm.json" || { echo "!! warm-up request failed: $(head -c 300 "$TMP/warm.json")" >&2; exit 1; }
grep -iE "Speculative backend|Loaded model" "$LOG" | tail -2

echo "== benchmark"
OUT="$ROOT/bench/results/$(date +%Y-%m-%d_%H%M)-isolated-$MODEL"
mkdir -p "$OUT"
"$BZ" benchmark --url "http://127.0.0.1:$PORT" --api-key "$KEY" --model "$MODEL" "$@" 2>&1 | grep -v "warm-up \.\.\." | tee "$OUT/omlx.txt"

# contamination audit: loads, requests, concurrent batches
LOADS=$(grep -cE "Loading model:|Loaded model:" "$LOG")
SERVED=$(grep -c "Chat completion: model=" "$LOG")
BATCHED=$(grep -cE "batch activated for [2-9]" "$LOG")
{ echo "expected_requests~=$(( 3 + 2 + 2 * 10 + 2 * 5 ))"; echo "served_requests=$SERVED"; echo "batched_events=$BATCHED"; } | tee "$OUT/omlx_check.txt"
echo "== model-load log lines: $LOADS (2 = one load of the only model served)"
[ "$SERVED" -le 40 ] || echo "!! more requests served than this benchmark sends — check the log"
[ "$BATCHED" = "0" ] || [ -n "${OMLX_MAX_CONC:-}" ] || echo "!! concurrent batching happened; numbers are optimistic vs single-request"
echo "== results in $OUT"
