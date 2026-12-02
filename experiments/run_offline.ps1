# E1-E6: the whole offline evaluation. No GPU, ~15 s.
# Every number in docs/, report/ and README comes from this script.
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

python -m kvtier.cli fetch mooncake-conversation mooncake-toolagent mooncake-synthetic
python -m kvtier.cli eval --limit 4000 --ttft-slo 2000 --tpot-slo 50

# per-trace detail (optional, same data, separate figures)
python -m kvtier.cli stats mooncake-conversation mooncake-toolagent mooncake-synthetic
python -m kvtier.cli demand --trace mooncake-toolagent --limit 4000
python -m kvtier.cli tier --model qwen3-8b --gpu rtx3090ti

Write-Host "`nresults/ and figures/ refreshed. Next: python mocktest/run_mocktest.py"
