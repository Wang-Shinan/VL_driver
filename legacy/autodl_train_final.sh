#!/bin/bash
# ==============================================================================
# AutoDL RTX 5090 单卡训练脚本 - 完整版
# 数据集：SUSCAPE q6（驾驶规划），单图 front 相机
# 模型：Qwen2.5-VL-7B-Instruct + LoRA
# ==============================================================================
set -e

# 路径配置
MODEL_DIR="/root/autodl-tmp/model_cache/Qwen2.5-VL-7B-Instruct"
DATA_DIR="/autodl-fs/data/autodrive-multimodal/data/q6"
OUTPUT_DIR="/autodl-fs/data/autodrive-multimodal/output/qwen25vl-7b-q6-lora-front"
PYTHON="/root/miniconda3/bin/python"

# LoRA 参数（RTX 5090 24GB + QLoRA 4bit）
LORA_RANK=32
LORA_ALPHA=64
NUM_EPOCHS=3
BATCH_SIZE=1
GRAD_ACCUM=16
LR=2e-4
MAX_LENGTH=2048
MAX_PIXELS=1003520

echo "============================================================"
echo "  RTX 5090 训练 - Qwen2.5-VL-7B + LoRA"
echo "============================================================"
echo "  模型: $MODEL_DIR"
echo "  数据: $DATA_DIR"
echo "  LoRA: rank=$LORA_RANK alpha=$LORA_ALPHA"
echo "  batch=$BATCH_SIZE grad_accum=$GRAD_ACCUM lr=$LR epochs=$NUM_EPOCHS"
echo "============================================================"

# 检查
if [ ! -f "$MODEL_DIR/model.safetensors.index.json" ]; then
    echo "[ERROR] 模型不存在: $MODEL_DIR"
    exit 1
fi
TRAIN_FILE="$DATA_DIR/q6_train.json"
if [ ! -f "$TRAIN_FILE" ]; then
    echo "[ERROR] 训练数据不存在: $TRAIN_FILE"
    exit 1
fi
echo "[OK] 模型和数据就绪"

# 开始训练
echo "[INFO] 开始训练..."
$PYTHON -u /autodl-fs/data/autodrive-multimodal/scripts/train_q6.py \
    --model_name "$MODEL_DIR" \
    --train_data "$DATA_DIR/q6_train.json" \
    --val_data "$DATA_DIR/q6_val.json" \
    --output_dir "$OUTPUT_DIR" \
    --lora_rank $LORA_RANK \
    --lora_alpha $LORA_ALPHA \
    --num_epochs $NUM_EPOCHS \
    --batch_size $BATCH_SIZE \
    --grad_accum $GRAD_ACCUM \
    --learning_rate $LR \
    --max_length $MAX_LENGTH \
    --max_pixels $MAX_PIXELS \
    2>&1

echo ""
echo "============================================================"
echo "  训练完成！"
echo "  模型: $OUTPUT_DIR"
echo "============================================================"
