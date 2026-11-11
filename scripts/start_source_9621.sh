#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
ENV_FILE=${LIGHTRAG_ENV_FILE:-"$ROOT/config/runtime/source-9621.env"}
PID_FILE=${LIGHTRAG_PID_FILE:-/root/MasterRAG/runtime/source-9621.pid}
LOG_FILE=${LIGHTRAG_LOG_FILE:-/root/MasterRAG/runtime/source-9621.log}

if [[ -s "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
  echo "9621 is already running with PID $(cat "$PID_FILE")" >&2
  exit 1
fi

set -a
source "$ENV_FILE"
set +a
mkdir -p "$(dirname "$PID_FILE")" "$(dirname "$LOG_FILE")"
cd "$ROOT"
nohup env PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}" \
  "$ROOT/.venv/bin/lightrag-server" \
  --host "${HOST:-0.0.0.0}" --port "${PORT:-9621}" \
  >>"$LOG_FILE" 2>&1 < /dev/null &
echo $! > "$PID_FILE"
echo "started 9621 with PID $(cat "$PID_FILE")"
