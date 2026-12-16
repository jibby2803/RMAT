#!/usr/bin/env bash
# Gradio demo. Start the VLM first in another terminal:
#   GPU_MEM_UTIL=0.75 bash scripts/host_vlm.sh
# then:
#   bash scripts/app.sh                 # http://localhost:7860
#   bash scripts/app.sh --port 7861 --share
set -euo pipefail

cd "$(dirname "$0")/.."
source .venv/bin/activate

python -m src.app "$@"
