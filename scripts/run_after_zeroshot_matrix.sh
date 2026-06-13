#!/bin/bash
set -euo pipefail

WAIT_PATTERN="${1:-run_zeroshot_matrix.sh}"

while pgrep -af "$WAIT_PATTERN" >/dev/null 2>&1; do
  sleep 300
done

cd /root/VL_driver
source /root/miniconda3/etc/profile.d/conda.sh

COMMON_SET=(
  data.sharegpt_dir=/root/autodl-fs/suscape_qa_sharegpt
  data.scenes_dir=/root/autodl-fs/suscape_scenes
  data.data_root=/root/autodl-fs/VL_driver/data
)

run_exp() {
  local config="$1"
  echo "===== $(date '+%F %T') START $config ====="
  conda run --no-capture-output -n base python -u -m autodrive.cli experiment \
    --config "$config" \
    --set "${COMMON_SET[@]}"
  echo "===== $(date '+%F %T') DONE  $config ====="
}

run_exp configs/experiments/compare_lora_rank.yaml
run_exp configs/experiments/compare_lora_dora.yaml
run_exp configs/experiments/compare_finetune_vs_zeroshot.yaml
run_exp configs/experiments/compare_visual_input.yaml
