# H2-H4: vLLM serving sweep. The server runs in WSL2 (vLLM has no Windows build),
# the replayer runs here and talks to it over localhost forwarding.
#
# Start the server in a WSL shell first, one KV size at a time:
#   export HF_HOME=/mnt/d/hf
#   ~/vllm/bin/vllm serve Qwen/Qwen3-8B --dtype bfloat16 --max-model-len 8192 \
#     --kv-cache-memory-bytes $((4*1024*1024*1024)) --enable-prefix-caching --port 8000
# then:  .\experiments\run_hardware.ps1 kv4GiB_prefixON
param([string]$Tag = "untagged")

$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

# record the machine state alongside the numbers
nvidia-smi --query-gpu=name,driver_version,memory.total,clocks.max.sm,power.limit `
  --format=csv | Out-File -Encoding utf8 results\env.csv

try {
  $models = Invoke-RestMethod "http://127.0.0.1:8000/v1/models" -TimeoutSec 10
  $id = $models.data[0].id
  Write-Host "server is up, model id: $id"
} catch {
  Write-Error "no vLLM server on 127.0.0.1:8000 - start it in WSL first (see header)"
}

# warm-up is discarded; three measured repeats follow
python -m kvtier.cli bench --trace mooncake-toolagent --scale 0.25 --model-id $id `
  --limit 60 --tag "warmup_$Tag"
foreach ($i in 1..3) {
  python -m kvtier.cli bench --trace mooncake-toolagent --scale 0.25 --model-id $id `
    --limit 300 --concurrency 32 --max-output 64 --tag "${Tag}_run$i"
}

Write-Host "`nappended to results/bench.jsonl - compare p50/p99 and prefix_hit_rate across tags"
