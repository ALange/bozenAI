#!/bin/bash
# Head-to-head benchmark: oMLX vs bozenai on the same model, same prompts, same client (`bozenai benchmark --url`).
#
#   bench/compare_omlx.sh [--model NAME] [--ctx LIST] [--reps N] [--cooldown SECONDS] [--no-restore]
#
# What it does:
#   1. starts oMLX if needed, warms it up, runs the benchmark against it (contexts above 262144 are rejected by oMLX)
#   2. stops oMLX, starts `bozenai serve` with a context large enough for the biggest test, runs the same benchmark
#   3. stops bozenai, restarts oMLX if it was running before (unless --no-restore)
#   4. writes bench/results/<timestamp>/{omlx.txt,bozenai.txt,report.md,chart.html,chart.png} and prints the report
#
# Before running: make sure nothing else is using oMLX (other apps or agents). The script checks the oMLX log and warns
# if other requests were served during the measurement. The two servers cannot run at the same time (one ~140 GB model each).
set -euo pipefail

MODEL="Qwen3.8-Flash-Next-Uncensored-oQ6e-mtp"
CTX="1024,4096,16384,32768,65536,131072,260000,524000,1048000"
REPS=2
COOLDOWN=120
RESTORE=1
while [ $# -gt 0 ]; do
  case "$1" in
    --model) MODEL="$2"; shift 2 ;;
    --ctx) CTX="$2"; shift 2 ;;
    --reps) REPS="$2"; shift 2 ;;
    --cooldown) COOLDOWN="$2"; shift 2 ;;
    --no-restore) RESTORE=0; shift ;;
    -h|--help) sed -n 2,14p "$0"; exit 0 ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
done

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BZ="$ROOT/target/release/bozenai"; [ -x "$BZ" ] || BZ="$(command -v bozenai || true)"
[ -x "$BZ" ] || { echo "bozenai binary not found (build with: cargo build --release)" >&2; exit 1; }
OMLX="$HOME/.omlx/bin/omlx"
[ -x "$OMLX" ] || { echo "oMLX CLI not found at $OMLX" >&2; exit 1; }
OUT="$ROOT/bench/results/$(date +%Y-%m-%d_%H%M)"
mkdir -p "$OUT"
OMLX_LOG="$HOME/.omlx/logs/server.log"
BZ_PORT=8080
OMLX_PORT=8000
# the oMLX API key is read locally and only sent to 127.0.0.1
KEY="$(python3 -c "import json,os;print(json.load(open(os.path.expanduser('~/.omlx/settings.json')))['auth']['api_key'])" 2>/dev/null || true)"
MAXCTX=$(echo "$CTX" | tr ',' '\n' | sort -n | tail -1)
BZ_CTX=$((MAXCTX + 4096))

omlx_up() { curl -s -m 5 -o /dev/null -w "%{http_code}" -H "Authorization: Bearer $KEY" "http://127.0.0.1:$OMLX_PORT/v1/models" 2>/dev/null | grep -q 200; }
wait_for() { local what="$1" check="$2"; for _ in $(seq 1 240); do if eval "$check"; then return 0; fi; sleep 5; done; echo "$what did not become ready" >&2; return 1; }

OMLX_WAS_UP=0; omlx_up && OMLX_WAS_UP=1
if pgrep -f "bozenai serve" >/dev/null; then echo "a bozenai server is already running; stop it first" >&2; exit 1; fi

echo "== results in $OUT"
echo "== model $MODEL | contexts $CTX | reps $REPS | cooldown ${COOLDOWN}s"

# ---- 1. oMLX
if [ $OMLX_WAS_UP = 0 ]; then echo "== starting oMLX"; "$OMLX" start >/dev/null; fi
wait_for "oMLX" omlx_up
LOG_START=$(wc -l < "$OMLX_LOG" 2>/dev/null || echo 0)
echo "== benchmarking oMLX (about 15 minutes)"
"$BZ" benchmark --url "http://127.0.0.1:$OMLX_PORT" --api-key "$KEY" --model "$MODEL" --reps "$REPS" --ctx "$CTX" 2>&1 | grep -v "warm-up" | tee "$OUT/omlx.txt"
# contamination check: requests served by oMLX during the run that were not ours
NCTX_OK=$(echo "$CTX" | tr ',' '\n' | awk '$1 <= 262144' | wc -l | tr -d ' ')
EXPECTED=$((2 + REPS * 10 + 2 * (1 + NCTX_OK)))
SERVED=$(tail -n +"$((LOG_START + 1))" "$OMLX_LOG" 2>/dev/null | grep -c "Chat completion: model=" || true)
BATCHED=$(tail -n +"$((LOG_START + 1))" "$OMLX_LOG" 2>/dev/null | grep -c "batch activated for [2-9]" || true)
{ echo "expected_requests=$EXPECTED"; echo "served_requests=$SERVED"; echo "batched_events=$BATCHED"; } > "$OUT/omlx_check.txt"
if [ "$SERVED" -gt "$EXPECTED" ] || [ "$BATCHED" -gt 0 ]; then
  echo "!! WARNING: oMLX served $SERVED requests during the run (this benchmark sends $EXPECTED) and batched $BATCHED times:"
  echo "!! another client used oMLX concurrently, so its numbers are pessimistic. Re-run when nothing else uses oMLX."
fi

# ---- 2. bozenai
echo "== stopping oMLX"; "$OMLX" stop >/dev/null || true
sleep 5
echo "== cooldown ${COOLDOWN}s (thermal fairness)"; sleep "$COOLDOWN"
echo "== starting bozenai serve (ctx $BZ_CTX)"
"$BZ" serve --model "$MODEL" --port "$BZ_PORT" --ctx "$BZ_CTX" > "$OUT/bozenai_serve.log" 2>&1 &
BZ_PID=$!
trap 'kill $BZ_PID 2>/dev/null || true' EXIT
wait_for "bozenai" "grep -q listening '$OUT/bozenai_serve.log'"
echo "== benchmarking bozenai (about 25 minutes with 1M context)"
"$BZ" benchmark --url "http://127.0.0.1:$BZ_PORT" --model "$MODEL" --reps "$REPS" --ctx "$CTX" 2>&1 | grep -v "warm-up" | tee "$OUT/bozenai.txt"
kill $BZ_PID 2>/dev/null || true; wait $BZ_PID 2>/dev/null || true
trap - EXIT

# ---- 3. restore oMLX
if [ $RESTORE = 1 ] && [ $OMLX_WAS_UP = 1 ]; then echo "== restarting oMLX"; "$OMLX" start >/dev/null || true; fi

# ---- 4. report
python3 "$ROOT/bench/compare_report.py" "$OUT/omlx.txt" "$OUT/bozenai.txt" --out "$OUT" --check "$OUT/omlx_check.txt"
echo "== done: $OUT/report.md, $OUT/chart.png"
