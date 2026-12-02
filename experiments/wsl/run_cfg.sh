#!/usr/bin/env bash
# One vLLM configuration per WSL session: start, wait, measure, exit.
#
# Why one per session: WSL tears the VM session down when the launching process
# exits, which takes the server with it — so each run cleans up by construction.
# And killing a previous engine by *pattern* from inside the script also matches
# the session wrapper, so a stale engine is killed by PID instead.
#
#   bash run_cfg.sh <kv_bytes> <on|off> <offload_gib> <tag> [limit]
set -u
KV="$1"; PREFIX="$2"; OFFLOAD="$3"; TAG="$4"; LIMIT="${5:-120}"
REPO=/mnt/d/projects/KV-Tier
PY=/opt/vllm/bin/python
export HF_HOME=/root/hf PATH="/opt/vllm/bin:$PATH" \
       VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_LOGGING_LEVEL=WARNING
# expandable_segments avoids fragmentation OOM on a nearly full card, but vLLM's
# OffloadingConnector refuses to run with it, so the offload configs go without.
if [ "$OFFLOAD" = "0" ]; then
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
else
  unset PYTORCH_CUDA_ALLOC_CONF
fi
mkdir -p /mnt/d/wsl/logs

# No killing here. SIGKILL on an engine holding the GPU has taken the whole WSL
# session down (Wsl/Service/ERROR_NETNAME_DELETED), so the caller does a
# `wsl --shutdown` between configurations instead and this script assumes a clean VM.
if ss -lptnH 'sport = :8000' 2>/dev/null | grep -q pid=; then
  echo "PORT 8000 BUSY - run 'wsl --shutdown' first"; exit 1
fi

ARGS=(serve Qwen/Qwen3-8B --dtype bfloat16 --max-model-len 8192 --max-num-seqs 32
      --block-size 16 --enforce-eager --gpu-memory-utilization 0.85
      --kv-cache-memory-bytes "$KV" --port 8000)
[ "$PREFIX" = "on" ] && ARGS+=(--enable-prefix-caching) || ARGS+=(--no-enable-prefix-caching)
[ "$OFFLOAD" != "0" ] && ARGS+=(--kv-offloading-backend native --kv-offloading-size "$OFFLOAD")

echo "=== $TAG (KV $KV bytes, prefix $PREFIX, offload $OFFLOAD GiB)"
nohup /opt/vllm/bin/vllm "${ARGS[@]}" > "/mnt/d/wsl/logs/$TAG.log" 2>&1 &
SRV=$!
for i in $(seq 1 90); do
  curl -sf http://127.0.0.1:8000/health > /dev/null 2>&1 && { echo "ready after $((i*5))s"; break; }
  kill -0 "$SRV" 2>/dev/null || { echo "SERVER DIED"; grep -oE "ValueError:.*|OutOfMemoryError:.*" "/mnt/d/wsl/logs/$TAG.log" | head -2; exit 1; }
  sleep 5
done
curl -sf http://127.0.0.1:8000/health > /dev/null 2>&1 || { echo "TIMEOUT"; exit 1; }
grep -oE "GPU KV cache size: [0-9,]+ tokens" "/mnt/d/wsl/logs/$TAG.log" | head -1

cd "$REPO" || exit 1
$PY -m kvtier.cli bench --trace mooncake-toolagent --scale 0.25 --model-id Qwen/Qwen3-8B \
    --limit 24 --concurrency 8 --max-output 16 --tag "warmup_$TAG" > /dev/null 2>&1
$PY -m kvtier.cli bench --trace mooncake-toolagent --scale 0.25 --model-id Qwen/Qwen3-8B \
    --limit "$LIMIT" --concurrency 8 --max-output 16 --tag "$TAG" \
  | grep -E '"(ttft_p50|ttft_p99|tpot_p50|prefix_hit_rate|request_throughput|slo_attainment|failed)"'
echo "CFG DONE $TAG"
