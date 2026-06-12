#!/bin/bash
# ==============================================================================
# AutoDL 训练脚本 - 适配 AutoDL 环境
# 关键改动：使用本地模型路径、适配 autodl-tmp 数据盘
# ==============================================================================

set -e

# ==================== AutoDL 路径配置 ====================
WORK_DIR="/root/autodl-tmp/autodrive-multimodal"
MODEL_CACHE="/root/autodl-tmp/model_cache"

# 模型路径（优先本地缓存，否则用 HuggingFace ID）
if [ -d "$MODEL_CACHE/Qwen2.5-VL-7B-Instruct" ]; then
    MODEL_PATH="$MODEL_CACHE/Qwen2.5-VL-7B-Instruct"
elif [ -d "$MODEL_CACHE/Qwen/Qwen2___5-VL-7B-Instruct" ]; then
    MODEL_PATH="$MODEL_CACHE/Qwen/Qwen2___5-VL-7B-Instruct"
else
    MODEL_PATH="Qwen/Qwen2.5-VL-7B-Instruct"
fi

DATA_DIR="$WORK_DIR/data/q6"
OUTPUT_DIR="$WORK_DIR/output/qwen25vl-7b-q6-lora"

# ==================== 训练参数 ====================
LORA_RANK=64
LORA_ALPHA=128
NUM_EPOCHS=3
BATCH_SIZE=1
GRAD_ACCUM=8
LEARNING_RATE=1e-4
MAX_LENGTH=2048
MAX_PIXELS=1003520

# ==================== 激活环境 ====================
eval "$(conda shell.bash hook)"
conda activate qwen_vl

echo "============================================================"
echo "  AutoDL 训练 - Qwen2.5-VL-7B LoRA"
echo "============================================================"
echo "  模型: $MODEL_PATH"
echo "  数据: $DATA_DIR"
echo "  输出: $OUTPUT_DIR"
echo "============================================================"

# ==================== 检查数据 ====================
TRAIN_FILE="$DATA_DIR/q6_train.json"
VAL_FILE="$DATA_DIR/q6_val.json"

if [ ! -f "$TRAIN_FILE" ]; then
    echo "[ERROR] 训练数据不存在: $TRAIN_FILE"
    echo "请先上传数据或运行 autodl_setup.sh"
    exit 1
fi

# 统计数据量
TRAIN_COUNT=$(python3 -c "import json; print(len(json.load(open('$TRAIN_FILE'))))")
VAL_COUNT=$(python3 -c "import json; print(len(json.load(open('$VAL_FILE'))))" 2>/dev/null || echo "0")
echo "  训练样本: $TRAIN_COUNT"
echo "  验证样本: $VAL_COUNT"

# ==================== 开始训练 ====================
echo ""
echo "开始训练..."
echo ""

CUDA_VISIBLE_DEVICES=0 swift sft \
    --model "$MODEL_PATH" \
    --model_type qwen2_5_vl \
    --dataset_path "$TRAIN_FILE" \
    $( [ -f "$VAL_FILE" ] && echo "--val_dataset_path $VAL_FILE" ) \
    --output_dir "$OUTPUT_DIR" \
    --num_train_epochs $NUM_EPOCHS \
    --per_device_train_batch_size $BATCH_SIZE \
    --gradient_accumulation_steps $GRAD_ACCUM \
    --learning_rate $LEARNING_RATE \
    --lora_rank $LORA_RANK \
    --lora_alpha $LORA_ALPHA \
    --lora_target_modules all \
    --max_length $MAX_LENGTH \
    --warmup_ratio 0.05 \
    --save_strategy epoch \
    --eval_strategy epoch \
    --bf16 true \
    --max_pixels $MAX_PIXELS \
    --report_to tensorboard \
    --logging_steps 10 \
    --save_total_limit 3 \
    --gradient_checkpointing true

echo ""
echo "============================================================"
echo "  训练完成！"
echo "  模型: $OUTPUT_DIR"
echo "  TensorBoard: tensorboard --logdir $OUTPUT_DIR"
echo "============================================================"
