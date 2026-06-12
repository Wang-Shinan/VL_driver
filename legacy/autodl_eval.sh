#!/bin/bash
# ==============================================================================
# AutoDL 推理+评估脚本
# ==============================================================================

set -e

WORK_DIR="/root/autodl-tmp/autodrive-multimodal"
MODEL_CACHE="/root/autodl-tmp/model_cache"
OUTPUT_DIR="$WORK_DIR/output"

# 模型路径
if [ -d "$MODEL_CACHE/Qwen2.5-VL-7B-Instruct" ]; then
    BASE_MODEL="$MODEL_CACHE/Qwen2.5-VL-7B-Instruct"
else
    BASE_MODEL="Qwen/Qwen2.5-VL-7B-Instruct"
fi

LORA_PATH="$OUTPUT_DIR/qwen25vl-7b-q6-lora/checkpoint-best"
TEST_DATA="$WORK_DIR/data/q6/q6_test.json"

eval "$(conda shell.bash hook)"
conda activate qwen_vl

echo "============================================================"
echo "  AutoDL 推理 + 评估"
echo "============================================================"

# ==================== 1. 微调模型推理 ====================
echo "[1/3] 微调模型推理..."
python3 "$WORK_DIR/scripts/inference.py" \
    --model-name "$BASE_MODEL" \
    --lora-path "$LORA_PATH" \
    --mode dataset \
    --data-path "$TEST_DATA" \
    --output-path "$OUTPUT_DIR/predictions/q6_finetuned.json" \
    --temperature 0.1

# ==================== 2. 基线推理（Zero-shot） ====================
echo ""
echo "[2/3] 基线模型推理 (Zero-shot)..."
python3 "$WORK_DIR/scripts/inference.py" \
    --model-name "$BASE_MODEL" \
    --mode dataset \
    --data-path "$TEST_DATA" \
    --output-path "$OUTPUT_DIR/predictions/q6_baseline.json" \
    --temperature 0.1 \
    --max-samples 200

# ==================== 3. 评估 ====================
echo ""
echo "[3/3] 评估..."

python3 "$WORK_DIR/scripts/evaluate.py" \
    --predictions "$OUTPUT_DIR/predictions/q6_finetuned.json" \
    --output-dir "$OUTPUT_DIR/eval/finetuned" \
    --task q6

python3 "$WORK_DIR/scripts/evaluate.py" \
    --predictions "$OUTPUT_DIR/predictions/q6_baseline.json" \
    --output-dir "$OUTPUT_DIR/eval/baseline" \
    --task q6

python3 "$WORK_DIR/scripts/evaluate.py" \
    --compare \
    --compare-dirs "$OUTPUT_DIR/eval/finetuned" "$OUTPUT_DIR/eval/baseline" \
    --compare-labels "LoRA Fine-tuned" "Zero-shot Baseline" \
    --output-dir "$OUTPUT_DIR/eval/comparison" \
    --task q6

echo ""
echo "============================================================"
echo "  全部完成！"
echo "  评估结果: $OUTPUT_DIR/eval/"
echo "  对比图表: $OUTPUT_DIR/eval/comparison/"
echo "============================================================"
