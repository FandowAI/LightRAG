#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
ENV_FILE=${LIGHTRAG_ENV_FILE:-"$ROOT/config/runtime/source-9621.env"}
PROFILE_FILE=${LIGHTRAG_WORKSPACE_PROFILE_FILE:-"$ROOT/config/runtime/workspace-profile-9621.yaml"}
PID_FILE=${LIGHTRAG_PID_FILE:-/root/MasterRAG/runtime/source-9621.pid}
LOG_FILE=${LIGHTRAG_LOG_FILE:-/root/MasterRAG/runtime/source-9621.log}
MANAGER_CODE_ROOT=${LIGHTRAG_MANAGER_CODE_ROOT:-"$ROOT"}

set -a
source "$ENV_FILE"
set +a
MCP_PORT=${LIGHTRAG_BATCH_MCP_PORT:-9629}
MCP_DIR="$ROOT/batch_mcp"
MCP_PYTHON="$MCP_DIR/.venv/bin/python"
if [[ ! -x "$MCP_PYTHON" || "$MCP_DIR/uv.lock" -nt "$MCP_DIR/.venv/.synced" ]]; then
  uv sync --project "$MCP_DIR" --locked --no-dev --python "$ROOT/.venv/bin/python"
  touch "$MCP_DIR/.venv/.synced"
fi
mkdir -p "$(dirname "$PID_FILE")" "$(dirname "$LOG_FILE")"

start_mcp() {
  local pid=$1
  nohup env -i PATH="$PATH" \
    LIGHTRAG_BATCH_MCP_HOSTS="${LIGHTRAG_BATCH_MCP_HOSTS:-localhost:$MCP_PORT,127.0.0.1:$MCP_PORT,10.10.115.253:$MCP_PORT}" \
    flock -n -F "$PID_FILE.mcp.$pid.lock" \
    "$MCP_PYTHON" -I "$MCP_DIR/supervisor.py" "$pid" "${HOST:-0.0.0.0}" "${PORT:-9621}" "$MCP_PORT" \
    >>"$LOG_FILE" 2>&1 </dev/null &
  echo "MCP: port $MCP_PORT/mcp (following LightRAG PID $pid)"
}

# Reattach to the existing manager after a deployment without restarting its batches.
existing=$(lsof -nP -tiTCP:"${PORT:-9621}" -sTCP:LISTEN 2>/dev/null || true)
if [[ -n "$existing" ]]; then
  if [[ "$existing" =~ ^[0-9]+$ && "$(readlink "/proc/$existing/cwd")" == "$ROOT" ]] &&
     grep -Fzxq "$ROOT/.venv/bin/lightrag-server" "/proc/$existing/cmdline"; then
    echo "$existing" > "$PID_FILE"
    start_mcp "$existing"
    exit 0
  fi
  echo "LightRAG port already occupied by another service" >&2
  exit 1
fi
if [[ -s "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
  echo "LightRAG is already starting with PID $(cat "$PID_FILE")" >&2
  exit 1
fi
if [[ -f "$PROFILE_FILE" ]]; then
  eval "$(PYTHONPATH="$ROOT" "$ROOT/.venv/bin/python" \
    "$ROOT/scripts/render_workspace_profile_env.py" --profile "$PROFILE_FILE")"
fi
cd "$ROOT"
if [[ "${LIGHTRAG_FOREGROUND:-false}" == "true" ]]; then
  echo $$ > "$PID_FILE"
  start_mcp "$$"
  exec env PYTHONPATH="$MANAGER_CODE_ROOT:$ROOT${PYTHONPATH:+:$PYTHONPATH}" \
    "$ROOT/.venv/bin/lightrag-server" \
    --host "${HOST:-0.0.0.0}" --port "${PORT:-9621}" \
    >>"$LOG_FILE" 2>&1
fi
nohup env PYTHONPATH="$MANAGER_CODE_ROOT:$ROOT${PYTHONPATH:+:$PYTHONPATH}" \
  "$ROOT/.venv/bin/lightrag-server" \
  --host "${HOST:-0.0.0.0}" --port "${PORT:-9621}" \
  >>"$LOG_FILE" 2>&1 < /dev/null &
rag_pid=$!
echo "$rag_pid" > "$PID_FILE"
start_mcp "$rag_pid"
echo "started 9621 with PID $rag_pid"
