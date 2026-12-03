#!/bin/bash
# Embedding-model benchmark on a PRIVATE oMLX instance (one-time API key, only this model), after stopping the shared oMLX; restarts it afterwards.
#   bench/bench_omlx_embed.sh <model-dir-name> [bench_embed.py args...]
set -uo pipefail
MODEL="${1:?usage: $0 <model-dir-name> [bench_embed.py args]}"; shift || true
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; OMLX="$HOME/.omlx/bin/omlx"; PORT="${BENCH_PORT:-8100}"
KEY="bench-$(openssl rand -hex 16)"
SRC="$(ls -d "$HOME"/.omlx/models/*/"$MODEL" 2>/dev/null | head -1)"; [ -d "$SRC" ] || { echo "model $MODEL not found" >&2; exit 1; }
TMP="$(mktemp -d /tmp/omlx-embbench.XXXXXX)"; SETTINGS_BAK="$TMP/settings.json.bak"
restore() {
  [ -f "$SETTINGS_BAK" ] && cp "$SETTINGS_BAK" "$HOME/.omlx/settings.json"
  for pid in $(lsof -ti "tcp:$PORT" -sTCP:LISTEN 2>/dev/null); do kill "$pid" 2>/dev/null; done
  sleep 3; for pid in $(lsof -ti "tcp:$PORT" -sTCP:LISTEN 2>/dev/null); do kill -9 "$pid" 2>/dev/null; done
  "$OMLX" start >/dev/null 2>&1 || true
  rm -rf "$TMP"
}
trap restore EXIT INT TERM
cp "$HOME/.omlx/settings.json" "$SETTINGS_BAK"
"$OMLX" stop >/dev/null 2>&1 || true; osascript -e 'quit app "oMLX"' >/dev/null 2>&1 || true; sleep 3
pkill -f "/Applications/oMLX.app/Contents/MacOS/oMLX" 2>/dev/null; pkill -f omlx-server 2>/dev/null; sleep 2
pgrep -f omlx-server >/dev/null && { echo "!! an oMLX server is still running" >&2; exit 1; }
mkdir -p "$TMP/models/$MODEL"; for f in "$SRC"/*; do ln -s "$f" "$TMP/models/$MODEL/$(basename "$f")"; done
nohup "$OMLX" serve --model-dir "$TMP/models" --port "$PORT" --api-key "$KEY" --headless >"$TMP/server.log" 2>&1 &
for _ in $(seq 1 60); do code=$(curl -s -m 3 -o /dev/null -w "%{http_code}" -H "Authorization: Bearer $KEY" "http://127.0.0.1:$PORT/v1/models"); [ "$code" = "200" ] && break; sleep 2; done
[ "$code" = "200" ] || { echo "private oMLX did not start"; tail -20 "$TMP/server.log"; exit 1; }
echo "== oMLX private instance up (model not loaded yet: the first request below includes the load)"
python3 "$ROOT/bench/${EMBED_SCRIPT:-bench_embed.py}" "http://127.0.0.1:$PORT/v1" "$MODEL" --key "$KEY" "$@"
echo "== oMLX server log: model loads / embedding requests"; grep -ciE "Loaded model|Loading model" "$TMP/server.log"
