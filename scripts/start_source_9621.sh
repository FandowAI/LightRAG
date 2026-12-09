#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
ENV_FILE=${LIGHTRAG_ENV_FILE:-"$ROOT/config/runtime/source-9621.env"}
PROFILE_FILE=${LIGHTRAG_WORKSPACE_PROFILE_FILE:-"$ROOT/config/runtime/workspace-profile-9621.yaml"}
PID_FILE=${LIGHTRAG_PID_FILE:-/root/MasterRAG/runtime/source-9621.pid}
LOG_FILE=${LIGHTRAG_LOG_FILE:-/root/MasterRAG/runtime/source-9621.log}
MANAGER_CODE_ROOT=${LIGHTRAG_MANAGER_CODE_ROOT:-/root/MasterRAG/runtime/manager-code/fp8-v2}

if [[ -s "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
  echo "9621 is already running with PID $(cat "$PID_FILE")" >&2
  exit 1
fi

set -a
source "$ENV_FILE"
set +a
if [[ -f "$PROFILE_FILE" ]]; then
  eval "$(PYTHONPATH="$ROOT" "$ROOT/.venv/bin/python" \
    "$ROOT/scripts/render_workspace_profile_env.py" --profile "$PROFILE_FILE")"
fi
mkdir -p "$(dirname "$PID_FILE")" "$(dirname "$LOG_FILE")"
cd "$ROOT"
if [[ "${LIGHTRAG_FOREGROUND:-false}" == "true" ]]; then
  echo $$ > "$PID_FILE"
  exec env PYTHONPATH="$MANAGER_CODE_ROOT:$ROOT${PYTHONPATH:+:$PYTHONPATH}" \
    "$ROOT/.venv/bin/lightrag-server" \
    --host "${HOST:-0.0.0.0}" --port "${PORT:-9621}" \
    >>"$LOG_FILE" 2>&1
fi
nohup env PYTHONPATH="$MANAGER_CODE_ROOT:$ROOT${PYTHONPATH:+:$PYTHONPATH}" \
  "$ROOT/.venv/bin/lightrag-server" \
  --host "${HOST:-0.0.0.0}" --port "${PORT:-9621}" \
  >>"$LOG_FILE" 2>&1 < /dev/null &
echo $! > "$PID_FILE"
echo "started 9621 with PID $(cat "$PID_FILE")"
