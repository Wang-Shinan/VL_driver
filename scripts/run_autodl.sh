#!/bin/bash
# ==============================================================================
# AutoDL 统一入口 —— 取代 legacy 里 5 个重复的 autodl_*/train_*/run_all 脚本。
# 只负责"环境准备 + 路径适配"，真正的工作全部转交给 `autodrive` CLI。
#
# 用法:
#   bash scripts/run_autodl.sh <command> --config <配置> [其它 autodrive 参数...]
# 例:
#   bash scripts/run_autodl.sh train --config configs/experiments/qwen7b_lora_sft.yaml
#   bash scripts/run_autodl.sh experiment --config configs/experiments/compare_peft_methods.yaml
# ==============================================================================
set -e

# ---- AutoDL 路径（可用环境变量覆盖）----
export AUTODRIVE_MODEL_CACHE="${AUTODRIVE_MODEL_CACHE:-/root/autodl-tmp/model_cache}"
export HF_HUB_DISABLE_STRICT_VALIDATION=1
export PYTHONPATH="${PWD}/src:${PYTHONPATH:-}"

# ---- 激活环境（若用 conda）----
if command -v conda &> /dev/null; then
    eval "$(conda shell.bash hook)" || true
    conda activate qwen_vl 2>/dev/null || true
fi

# ---- 转交给统一 CLI，并注入 AutoDL 默认路径（用户传入的 --set 仍在后面覆盖）----
if [ "${1:-}" = "experiment" ]; then
  exec python -m autodrive.cli "$@" --set \
    data.sharegpt_dir="${AUTODRIVE_SHAREGPT_DIR:-/root/autodl-fs/suscape_qa_sharegpt}" \
    data.scenes_dir="${AUTODRIVE_SCENES_DIR:-/root/autodl-fs/suscape_scenes}" \
    data.data_root="${AUTODRIVE_DATA_ROOT:-/root/autodl-fs/VL_driver/data}"
else
  exec python -m autodrive.cli "$@" --set \
    model.path="${AUTODRIVE_MODEL_PATH:-/root/autodl-fs/hf_models/Qwen2.5-VL-7B-Instruct}" \
    data.sharegpt_dir="${AUTODRIVE_SHAREGPT_DIR:-/root/autodl-fs/suscape_qa_sharegpt}" \
    data.scenes_dir="${AUTODRIVE_SCENES_DIR:-/root/autodl-fs/suscape_scenes}" \
    data.data_root="${AUTODRIVE_DATA_ROOT:-/root/autodl-fs/VL_driver/data}" \
    train.output_dir="${AUTODRIVE_OUTPUT_DIR:-/root/autodl-fs/VL_driver/output/qwen7b_lora_sft_q6}"
fi
