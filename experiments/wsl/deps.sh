#!/usr/bin/env bash
# vLLM's torch.compile path shells out to ninja; the WSL image has neither it nor
# a compiler by default.
export DEBIAN_FRONTEND=noninteractive
apt-get install -y -qq build-essential > /dev/null 2>&1
/opt/vllm/bin/pip install -q ninja 2>&1 | tail -1
echo "ninja: $(/opt/vllm/bin/python -c 'import shutil; print(shutil.which("ninja"))')"
echo "gcc:   $(gcc --version | head -1)"
export PATH="/opt/vllm/bin:$PATH"
echo "which ninja on PATH: $(which ninja)"
