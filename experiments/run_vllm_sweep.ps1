# H2-H4 sweep: five vLLM configurations, one per WSL session.
#
# Two WSL facts shape this script:
#   1. WSL ends the VM session when the launching process exits, which also ends
#      the server — so each configuration is a self-contained session.
#   2. SIGKILL on an engine that holds the GPU can take the whole session down
#      (Wsl/Service/ERROR_NETNAME_DELETED), so cleanup is `wsl --shutdown`, not kill.
#
#   .\experiments\run_vllm_sweep.ps1                      # all five
#   .\experiments\run_vllm_sweep.ps1 -Only kv3GiB_prefixON
param(
  [string]$Only = "",
  [int]$Limit = 120,
  [string]$Distro = "Ubuntu-22.04"
)

Set-Location (Split-Path $PSScriptRoot -Parent)
$GiB = 1073741824

$configs = @(
  @{ tag = "kv3GiB_prefixOFF";           kv = 3 * $GiB;          prefix = "off"; offload = 0 },
  @{ tag = "kv3GiB_prefixON";            kv = 3 * $GiB;          prefix = "on";  offload = 0 },
  @{ tag = "kv1.5GiB_prefixON";          kv = [int64](1.5*$GiB); prefix = "on";  offload = 0 },
  @{ tag = "kv4.5GiB_prefixON";          kv = [int64](4.5*$GiB); prefix = "on";  offload = 0 },
  @{ tag = "kv1.5GiB_prefixON_offload8"; kv = [int64](1.5*$GiB); prefix = "on";  offload = 8 }
)
if ($Only) { $configs = $configs | Where-Object { $_.tag -eq $Only } }

nvidia-smi --query-gpu=name,driver_version,memory.total,clocks.max.sm,power.limit `
  --format=csv | Out-File -Encoding utf8 results\env.csv

foreach ($c in $configs) {
  wsl --shutdown | Out-Null          # clean VM: no stale engine, no stale GPU memory
  $out = wsl -d $Distro -- bash /mnt/d/wsl/scripts/run_cfg.sh $c.kv $c.prefix $c.offload $c.tag $Limit 2>&1
  ($out -replace "`0","") | Where-Object { $_ -match '===|ready after|GPU KV cache|ttft_|tpot_|prefix_hit_rate|slo_attainment|failed|SERVER DIED|TIMEOUT|CFG DONE' } |
    ForEach-Object { Write-Host "  $_" }
}

wsl --shutdown | Out-Null
Write-Host "`nresults appended to results/bench.jsonl"
