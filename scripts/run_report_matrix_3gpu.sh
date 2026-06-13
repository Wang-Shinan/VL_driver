#!/bin/bash
set -euo pipefail

cd /root/VL_driver
source /root/miniconda3/etc/profile.d/conda.sh

LOG_ROOT=/root/autodl-fs/VL_driver/output/experiments/report_matrix_3gpu
mkdir -p "$LOG_ROOT"

COMMON_SET=(
  data.sharegpt_dir=/root/autodl-fs/suscape_qa_sharegpt
  data.scenes_dir=/root/autodl-fs/suscape_scenes
)

wait_parallel_reason_ablation() {
  local pid_root=/root/autodl-fs/VL_driver/output/experiments/parallel_reason_ablation
  while true; do
    local alive=0
    for pid_file in "$pid_root"/*.pid; do
      [ -f "$pid_file" ] || continue
      if test -d "/proc/$(cat "$pid_file")"; then
        alive=1
      fi
    done
    [ "$alive" -eq 0 ] && break
    echo "[$(date '+%F %T')] waiting for parallel_reason_ablation..."
    sleep 300
  done
}

launch() {
  local gpu="$1"
  local name="$2"
  local config="$3"
  local log="$LOG_ROOT/${name}.log"
  echo "[$(date '+%F %T')] launch gpu=$gpu name=$name config=$config"
  (
    export CUDA_VISIBLE_DEVICES="$gpu"
    conda run --no-capture-output -n base python -u -m autodrive.cli experiment \
      --config "$config" \
      --set "${COMMON_SET[@]}"
  ) >"$log" 2>&1 &
  echo $! >"$LOG_ROOT/${name}.pid"
}

wait_batch() {
  local failed=0
  for pid_file in "$LOG_ROOT"/q6_*.pid; do
    [ -f "$pid_file" ] || continue
    local pid
    pid="$(cat "$pid_file")"
    if ! wait "$pid"; then
      echo "[ERROR] failed: $(basename "$pid_file" .pid), see $LOG_ROOT/$(basename "$pid_file" .pid).log"
      failed=1
    fi
  done
  rm -f "$LOG_ROOT"/*.pid
  return "$failed"
}

summarize() {
  conda run --no-capture-output -n base python scripts/summarize_experiments.py \
    --experiments \
      compare_model_size \
      compare_zeroshot_vlms \
      compare_text_ablation \
      compare_label_format \
      compare_visual_input \
      q6_reason_3b_lora_balanced_single \
      q6_reason_3b_lora_unbalanced_single \
      q6_3b_lora_balanced_single \
      q6_balanced_subset_lora_rank16 \
      q6_balanced_subset_lora_rank32 \
      q6_balanced_subset_lora_rank64 \
      q6_balanced_subset_dora_rank32 \
    --output /root/autodl-fs/VL_driver/output/experiments/summary_report_matrix.csv
}

wait_parallel_reason_ablation
summarize || true

launch 0 q6_lora_rank16 configs/experiments/q6_balanced_subset_lora_rank16.yaml
launch 1 q6_lora_rank32 configs/experiments/q6_balanced_subset_lora_rank32.yaml
launch 2 q6_lora_rank64 configs/experiments/q6_balanced_subset_lora_rank64.yaml
wait_batch
summarize || true

launch 0 q6_dora_rank32 configs/experiments/q6_balanced_subset_dora_rank32.yaml
wait_batch
summarize

echo "[$(date '+%F %T')] report matrix done"
