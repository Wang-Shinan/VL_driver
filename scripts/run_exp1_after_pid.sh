#!/bin/bash
set -euo pipefail

WAIT_PID="${1:-}"
LOG_ROOT="${2:-/root/autodl-fs/VL_driver/output/experiments/compare_model_size}"
mkdir -p "$LOG_ROOT"

if [ -n "$WAIT_PID" ]; then
  while kill -0 "$WAIT_PID" 2>/dev/null; do
    sleep 300
  done
fi

cd /root/VL_driver
source /root/miniconda3/etc/profile.d/conda.sh
conda run -n base python -m autodrive.cli experiment \
  --config configs/experiments/compare_model_size.yaml \
  --set \
    data.sharegpt_dir=/root/autodl-fs/suscape_qa_sharegpt \
    data.scenes_dir=/root/autodl-fs/suscape_scenes \
    data.data_root=/root/autodl-fs/VL_driver/data
