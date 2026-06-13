#!/usr/bin/env bash
set -euo pipefail

# Launch three independent ablation jobs, one per visible GPU:
#   GPU0: q6_reason + upsample
#   GPU1: q6_reason + no balance
#   GPU2: q6 + upsample
#
# Logs and pids are written under /root/autodl-fs/VL_driver/output/experiments/parallel_reason_ablation.

ROOT="${ROOT:-/root/VL_driver}"
LOG_ROOT="${LOG_ROOT:-/root/autodl-fs/VL_driver/output/experiments/parallel_reason_ablation}"
SHAREGPT_DIR="${AUTODRIVE_SHAREGPT_DIR:-/root/autodl-fs/suscape_qa_sharegpt}"
SCENES_DIR="${AUTODRIVE_SCENES_DIR:-/root/autodl-fs/suscape_scenes}"

mkdir -p "$LOG_ROOT"
cd "$ROOT"
source /root/miniconda3/etc/profile.d/conda.sh

launch() {
  local gpu="$1"
  local name="$2"
  local cfg="$3"
  local log="$LOG_ROOT/${name}.log"
  echo "[launch] gpu=${gpu} name=${name} cfg=${cfg} log=${log}"
  nohup bash -lc "
    cd '$ROOT'
    source /root/miniconda3/etc/profile.d/conda.sh
    CUDA_VISIBLE_DEVICES='$gpu' conda run --no-capture-output -n base python -u -m autodrive.cli experiment \
      --config '$cfg' \
      --set data.sharegpt_dir='$SHAREGPT_DIR' data.scenes_dir='$SCENES_DIR'
  " >"$log" 2>&1 < /dev/null &
  echo "$!" > "$LOG_ROOT/${name}.pid"
}

launch 0 q6_reason_balanced configs/experiments/q6_reason_3b_lora_balanced_single.yaml
launch 1 q6_reason_unbalanced configs/experiments/q6_reason_3b_lora_unbalanced_single.yaml
launch 2 q6_balanced configs/experiments/q6_3b_lora_balanced_single.yaml

echo "[pids]"
cat "$LOG_ROOT"/*.pid
