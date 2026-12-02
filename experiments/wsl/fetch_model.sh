#!/usr/bin/env bash
# Download the model into the WSL ext4 disk. Copying it over /mnt/d (9p) runs at
# a couple of MB/s; downloading again is an order of magnitude faster.
set -u
export HF_HOME=/root/hf
export HF_HUB_DISABLE_XET=1
pkill -f "cp -r /mnt/d/hf" 2>/dev/null
rm -rf /root/hf/hub/models--Qwen--Qwen3-8B
/opt/vllm/bin/python - <<'PY'
from huggingface_hub import snapshot_download
p = snapshot_download("Qwen/Qwen3-8B",
                      allow_patterns=["*.json", "*.safetensors", "*.txt"],
                      max_workers=4)
print("downloaded to", p)
PY
du -sh /root/hf/hub/models--Qwen--Qwen3-8B
