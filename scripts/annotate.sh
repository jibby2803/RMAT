#!/usr/bin/env bash
# Annotate videos. Needs the VLM server (scripts/host_vlm.sh) for the VLM steps.
#   bash scripts/annotate.sh                                   # sample_data/test2.json, all steps
#   bash scripts/annotate.sh sample_data/sample_input.json --resume
#   bash scripts/annotate.sh sample_data/test2.json --steps sam2 --resume
set -euo pipefail

cd "$(dirname "$0")/.."
source .venv/bin/activate

INPUT=sample_data/test2.json
if [[ $# -gt 0 && "$1" != -* ]]; then
  INPUT="$1"
  shift
fi

python -m src.main --input "$INPUT" "$@"
