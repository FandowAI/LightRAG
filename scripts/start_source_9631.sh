#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
ENV_FILE=${LIGHTRAG_ENV_FILE:-"$ROOT/config/runtime/source-9631.env"}
DEPLOYMENT=${LIGHTRAG_BATCH_DEPLOYMENT:-"$ROOT/config/runtime/batch-control-9631.yaml"}
PID_FILE=${LIGHTRAG_PID_FILE:-/root/MasterRAG/runtime/source-9631.pid}
LOG_FILE=${LIGHTRAG_LOG_FILE:-/root/MasterRAG/runtime/source-9631.log}

if [[ -s "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
  echo "9631 is already running with PID $(cat "$PID_FILE")" >&2
  exit 1
fi

set -a
# The standalone batch manager reads LIGHTRAG_API_KEY directly from its
# process environment before the normal server config loader runs.
source "$ROOT/.env"
source "$ENV_FILE"
set +a
mkdir -p "$(dirname "$PID_FILE")" "$(dirname "$LOG_FILE")"
cd "$ROOT"
nohup env PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}" \
  "$ROOT/.venv/bin/python" -m lightrag.batch_control \
  --deployment "$DEPLOYMENT" \
  --ui-directory "$ROOT/lightrag/api/webui" \
  --host "${HOST:-0.0.0.0}" --port "${PORT:-9631}" \
  >>"$LOG_FILE" 2>&1 < /dev/null &
echo $! > "$PID_FILE"
echo "started 9631 Batch Control with PID $(cat "$PID_FILE")"
