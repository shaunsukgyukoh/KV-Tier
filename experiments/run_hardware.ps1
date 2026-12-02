# H2-H4: hardware measurement sweep. Needs the vLLM venv (docs/07-OPERATIONS.md section 3).
# Run the server yourself in another terminal, one KV size at a time, then run this.
#   vllm serve Qwen/Qwen3-8B --dtype bfloat16 --max-model-len 16384 `
#     --kv-cache-memory-bytes <bytes> --enable-prefix-caching --port 8000
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

if ($args[0]) { $tag = $args[0] } else { $tag = "untagged" }

nvidia-smi --query-gpu=name,driver_version,memory.total,clocks.max.sm,power.limit `
  --format=csv | Out-File -Encoding utf8 results\env.csv

# warm-up (discarded), then 3 measured repeats
python -m kvtier.cli bench --trace mooncake-toolagent --scale 0.25 --limit 60 --tag "warmup_$tag"
foreach ($i in 1..3) {
  python -m kvtier.cli bench --trace mooncake-toolagent --scale 0.25 `
    --limit 300 --concurrency 32 --max-output 64 --tag "$tag`_run$i"
}

Write-Host "`nappended to results/bench.jsonl — compare p50/p99 across tags"
