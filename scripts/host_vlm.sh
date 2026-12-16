#!/usr/bin/env bash
set -euo pipefail

cd /pfss/mlde/workspaces/mlde_wsp_IAS_SAMMerge/jibby/embodiedvlm/OC4VLA
source .venv_vllm/bin/activate

export HF_HOME=/pfss/mlde/workspaces/mlde_wsp_IAS_SAMMerge/jibby/hf_home
export FLASHINFER_WORKSPACE_BASE=/pfss/mlde/workspaces/mlde_wsp_IAS_SAMMerge/jibby/embodiedvlm/mycache

# export CUDA_VISIBLE_DEVICES=0,1

# Optional: cap vLLM GPU memory so SAM2 fits on the same GPU, e.g.
#   GPU_MEM_UTIL=0.75 bash scripts/host_vlm.sh
EXTRA_ARGS=()
if [[ -n "${GPU_MEM_UTIL:-}" ]]; then
  EXTRA_ARGS+=(--gpu-memory-utilization "${GPU_MEM_UTIL}")
fi

VLLM_USE_FLASHINFER_SAMPLER=0 vllm serve Qwen/Qwen3.6-35B-A3B \
  "${EXTRA_ARGS[@]}" \
  --quantization fp8 \
  --max-model-len 32768 \
  --limit-mm-per-prompt '{"image": 4, "video": 1}' \
  --mm-processor-kwargs '{"fps": 2}' \
  --allowed-local-media-path /pfss/mlde/workspaces/mlde_wsp_IAS_SAMMerge/jibby/embodiedvlm/OC4VLA/sample_data/ \
  --port 8000

