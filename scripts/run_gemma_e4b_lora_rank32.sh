#!/bin/bash
set -euo pipefail

cd /root/VL_driver
source /root/miniconda3/etc/profile.d/conda.sh

LOG_ROOT=/root/autodl-fs/VL_driver/output/experiments/gemma_e4b_balanced_subset_lora_rank32
mkdir -p "$LOG_ROOT"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"

conda run --no-capture-output -n base python -u -m autodrive.cli experiment \
  --config configs/experiments/gemma_e4b_balanced_subset_lora_rank32.yaml \
  --set \
    data.sharegpt_dir=/root/autodl-fs/suscape_qa_sharegpt \
    data.scenes_dir=/root/autodl-fs/suscape_scenes \
  2>&1 | tee "$LOG_ROOT/run.log"
