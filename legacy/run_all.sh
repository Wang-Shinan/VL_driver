#!/bin/bash
# ==============================================================================
# 端到端运行脚本 - 从数据预处理到训练到评估
# ==============================================================================

set -e

PROJECT_DIR="$HOME/Desktop/autodrive-multimodal"
DATA_DIR="$PROJECT_DIR/data"
OUTPUT_DIR="$PROJECT_DIR/output"

echo "============================================================"
echo "  自动驾驶多模态微调 - 端到端流水线"
echo "============================================================"

# ==================== Step 1: 数据预处理 ====================
echo ""
echo "[Step 1/4] 数据预处理..."
echo "------------------------------------------------------------"

# q6 任务（核心）
python3 "$PROJECT_DIR/scripts/prepare_data.py" \
    --task q6 \
    --sharegpt-dir ~/Desktop/suscape_qa_sharegpt \
    --scenes-dir ~/Desktop/suscape_scenes \
    --output-dir "$DATA_DIR" \
    --fix-paths

# q6_simple（结构化标签版，用于对比）
python3 "$PROJECT_DIR/scripts/prepare_data.py" \
    --task q6_simple \
    --sharegpt-dir ~/Desktop/suscape_qa_sharegpt \
    --scenes-dir ~/Desktop/suscape_scenes \
    --output-dir "$DATA_DIR" \
    --fix-paths

echo "[Step 1/4] 数据预处理完成！"

# ==================== Step 2: 训练 ====================
echo ""
echo "[Step 2/4] 开始 LoRA 微调..."
echo "------------------------------------------------------------"

# 使用 ms-swift 训练（推荐）
bash "$PROJECT_DIR/scripts/train_q6_lora.sh"

echo "[Step 2/4] 训练完成！"

# ==================== Step 3: 推理 ====================
echo ""
echo "[Step 3/4] 在测试集上推理..."
echo "------------------------------------------------------------"

TEST_DATA="$DATA_DIR/q6/q6_test.json"
PRED_OUTPUT="$OUTPUT_DIR/predictions/q6_test_pred.json"

# 微调模型推理
python3 "$PROJECT_DIR/scripts/inference.py" \
    --model-name Qwen/Qwen2.5-VL-7B-Instruct \
    --lora-path "$OUTPUT_DIR/qwen25vl-7b-q6-lora/checkpoint-best" \
    --mode dataset \
    --data-path "$TEST_DATA" \
    --output-path "$PRED_OUTPUT" \
    --temperature 0.1

# 原始模型推理（对比基线）
BASELINE_OUTPUT="$OUTPUT_DIR/predictions/q6_test_baseline.json"
python3 "$PROJECT_DIR/scripts/inference.py" \
    --model-name Qwen/Qwen2.5-VL-7B-Instruct \
    --mode dataset \
    --data-path "$TEST_DATA" \
    --output-path "$BASELINE_OUTPUT" \
    --temperature 0.1

echo "[Step 3/4] 推理完成！"

# ==================== Step 4: 评估 ====================
echo ""
echo "[Step 4/4] 评估与对比..."
echo "------------------------------------------------------------"

# 微调模型评估
python3 "$PROJECT_DIR/scripts/evaluate.py" \
    --predictions "$PRED_OUTPUT" \
    --output-dir "$OUTPUT_DIR/eval/finetuned" \
    --task q6

# 基线模型评估
python3 "$PROJECT_DIR/scripts/evaluate.py" \
    --predictions "$BASELINE_OUTPUT" \
    --output-dir "$OUTPUT_DIR/eval/baseline" \
    --task q6

# 对比
python3 "$PROJECT_DIR/scripts/evaluate.py" \
    --compare \
    --compare-dirs "$OUTPUT_DIR/eval/finetuned" "$OUTPUT_DIR/eval/baseline" \
    --compare-labels "LoRA Fine-tuned" "Zero-shot Baseline" \
    --output-dir "$OUTPUT_DIR/eval/comparison" \
    --task q6

echo ""
echo "============================================================"
echo "  全流程完成！"
echo "============================================================"
echo "  评估结果: $OUTPUT_DIR/eval/"
echo "  对比图表: $OUTPUT_DIR/eval/comparison/"
echo "============================================================"
