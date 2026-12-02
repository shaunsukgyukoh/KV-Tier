#!/usr/bin/env bash
# Run one vLLM configuration in the FOREGROUND.
#
# WSL shuts the VM down when the last session exits, which kills anything started
# with nohup and wipes /tmp. So the server must be the foreground process of a
# session that the caller keeps open (a background PowerShell task).
#
#   bash serve_fg.sh <kv_bytes> <prefix:on|off> <offload_gib> <tag> [eager:yes|no]
set -u
KV_BYTES="${1:-3221225472}"
PREFIX="${2:-on}"
OFFLOAD="${3:-0}"
TAG="${4:-untagged}"
EAGER="${5:-no}"

export HF_HOME=/root/hf
export PATH="/opt/vllm/bin:$PATH"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export VLLM_USE_FLASHINFER_SAMPLER=0
export VLLM_LOGGING_LEVEL=INFO

ARGS=(serve Qwen/Qwen3-8B
  --dtype bfloat16
  --max-model-len 8192
  --max-num-seqs 32
  --block-size 16
  --kv-cache-memory-bytes "$KV_BYTES"
  --port 8000)
[ "$PREFIX" = "on" ] && ARGS+=(--enable-prefix-caching) || ARGS+=(--no-enable-prefix-caching)
[ "$OFFLOAD" != "0" ] && ARGS+=(--kv-offloading-backend native --kv-offloading-size "$OFFLOAD")
[ "$EAGER" = "yes" ] && ARGS+=(--enforce-eager)

mkdir -p /mnt/d/wsl/logs
echo "CONFIG $TAG: ${ARGS[*]}"
exec /opt/vllm/bin/vllm "${ARGS[@]}" 2>&1 | tee "/mnt/d/wsl/logs/$TAG.log"
