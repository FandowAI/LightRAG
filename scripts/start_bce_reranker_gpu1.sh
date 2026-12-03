#!/usr/bin/env bash
set -euo pipefail

# Start the local BCE cross-encoder reranker through vLLM's pooling API.
# The defaults match the configuration used by the historical reranker service.

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
MODEL_PATH=${RERANK_MODEL_PATH:-/root/.cache/huggingface/hub/models--maidalun1020--bce-reranker-base_v1/snapshots/1ee3557910f69614ea39e8cc88ab7d68160be0ed}
VLLM_BIN=${VLLM_BIN:-/usr/local/miniforge3/envs/evalLM/bin/vllm}
RERANK_GPU=${RERANK_GPU:-0}
RERANK_HOST=${RERANK_HOST:-0.0.0.0}
RERANK_PORT=${RERANK_PORT:-9623}
RERANK_MODEL_NAME=${RERANK_MODEL_NAME:-bce-reranker-base_v1}
RERANK_MAX_MODEL_LEN=${RERANK_MAX_MODEL_LEN:-512}
RERANK_GPU_MEMORY_UTILIZATION=${RERANK_GPU_MEMORY_UTILIZATION:-0.04}
RERANK_MAX_NUM_SEQS=${RERANK_MAX_NUM_SEQS:-16}
RERANK_DTYPE=${RERANK_DTYPE:-float16}
RERANK_CONDA_PREFIX=${RERANK_CONDA_PREFIX:-/usr/local/miniforge3/envs/evalLM}

if [[ ! -x "$VLLM_BIN" ]]; then
  echo "vLLM executable not found or not executable: $VLLM_BIN" >&2
  exit 1
fi

if [[ ! -d "$MODEL_PATH" ]]; then
  echo "Reranker model directory not found: $MODEL_PATH" >&2
  exit 1
fi

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$RERANK_GPU"
export LD_LIBRARY_PATH="$RERANK_CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

echo "Starting reranker model: $RERANK_MODEL_NAME"
echo "Model path: $MODEL_PATH"
echo "CUDA device: $RERANK_GPU"
echo "Listening on: $RERANK_HOST:$RERANK_PORT"

exec "$VLLM_BIN" serve "$MODEL_PATH" \
  --host "$RERANK_HOST" \
  --port "$RERANK_PORT" \
  --runner pooling \
  --served-model-name "$RERANK_MODEL_NAME" \
  --max-model-len "$RERANK_MAX_MODEL_LEN" \
  --enforce-eager \
  --gpu-memory-utilization "$RERANK_GPU_MEMORY_UTILIZATION" \
  --max-num-seqs "$RERANK_MAX_NUM_SEQS" \
  --dtype "$RERANK_DTYPE"
