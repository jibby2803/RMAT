#!/usr/bin/env bash
# Render visualizations (keyframe montage + annotated video) from saved annotation json.
#   bash scripts/visualize_annotation.sh                                  # every json in sample_data/output
#   bash scripts/visualize_annotation.sh sample_data/output/episode_00.json
set -euo pipefail

cd "$(dirname "$0")/.."
source .venv/bin/activate

if [[ $# -eq 0 ]]; then
  set -- sample_data/output/*.json
fi

python -m src.visualize "$@"
