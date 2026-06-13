#!/bin/bash
set -euo pipefail

cd /root/VL_driver
source /root/miniconda3/etc/profile.d/conda.sh

LOG_ROOT=/root/autodl-fs/VL_driver/output/experiments/qwen7b_temporal_cot_schema
mkdir -p "$LOG_ROOT"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

conda run --no-capture-output -n base python -u -m autodrive.cli experiment \
  --config configs/experiments/qwen7b_temporal_cot_schema.yaml \
  --set \
    data.sharegpt_dir=/root/autodl-fs/suscape_qa_sharegpt \
    data.scenes_dir=/root/autodl-fs/suscape_scenes \
  2>&1 | tee "$LOG_ROOT/run.log"
