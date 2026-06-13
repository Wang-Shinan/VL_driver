#!/bin/bash
set -euo pipefail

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

run_exp configs/experiments/compare_model_size.yaml
run_exp configs/experiments/compare_text_ablation.yaml
run_exp configs/experiments/compare_label_format.yaml
run_exp configs/experiments/compare_zeroshot_vlms.yaml
