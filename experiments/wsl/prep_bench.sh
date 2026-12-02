#!/usr/bin/env bash
# The CLI imports plots -> matplotlib; the vLLM venv does not ship it.
/opt/vllm/bin/pip install -q matplotlib > /dev/null 2>&1
cd /mnt/d/projects/KV-Tier || exit 1
/opt/vllm/bin/python -c "import kvtier.cli, matplotlib, requests; print('cli import ok')"
