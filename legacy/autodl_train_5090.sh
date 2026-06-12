#!/bin/bash
# ==============================================================================
# AutoDL RTX 5090 24GB 专用训练脚本
# 使用 QLoRA 4-bit 量化，显存 ~18GB
# flash-attn 跳过（编译太慢，eager attention 也能跑）
# ==============================================================================

set -e

WORK_DIR="/root/autodl-tmp/autodrive-multimodal"
MODEL_CACHE="/root/autodl-tmp/model_cache"

# 模型路径
if [ -d "$MODEL_CACHE/Qwen2.5-VL-7B-Instruct" ]; then
    MODEL_PATH="$MODEL_CACHE/Qwen2.5-VL-7B-Instruct"
elif [ -d "$MODEL_CACHE/Qwen/Qwen2___5-VL-7B-Instruct" ]; then
    MODEL_PATH="$MODEL_CACHE/Qwen/Qwen2___5-VL-7B-Instruct"
else
    MODEL_PATH="Qwen/Qwen2.5-VL-7B-Instruct"
fi

DATA_DIR="$WORK_DIR/data/q6"
OUTPUT_DIR="$WORK_DIR/output/qwen25vl-7b-q6-qlora"

# ==================== QLoRA 参数（4-bit 量化） ====================
LORA_RANK=64
LORA_ALPHA=128
NUM_EPOCHS=3
BATCH_SIZE=1
GRAD_ACCUM=8
LEARNING_RATE=2e-4  # QLoRA 学习率可以稍高
MAX_LENGTH=2048
MAX_PIXELS=1003520

eval "$(conda shell.bash hook)"
conda activate qwen_vl

echo "============================================================"
echo "  RTX 5090 24GB - QLoRA 4-bit 训练"
echo "============================================================"
echo "  模型: $MODEL_PATH"
echo "  量化: 4-bit QLoRA"
echo "  LoRA rank: $LORA_RANK"
echo "  显存预估: ~18GB"
echo "============================================================"

# 检查数据
TRAIN_FILE="$DATA_DIR/q6_train.json"
VAL_FILE="$DATA_DIR/q6_val.json"

if [ ! -f "$TRAIN_FILE" ]; then
    echo "[ERROR] 训练数据不存在: $TRAIN_FILE"
    exit 1
fi

TRAIN_COUNT=$(python3 -c "import json; print(len(json.load(open('$TRAIN_FILE'))))" 2>/dev/null || echo "?")
echo "  训练样本: $TRAIN_COUNT"

# ==================== 训练（QLoRA 4-bit） ====================
echo ""
echo "开始训练..."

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
    --save_total_limit 2 \
    --gradient_checkpointing true \
    --quantization_bit 4 \
    --quantization_method bitsandbytes \
    --attn_implementation eager  # RTX 5090 无 flash-attn，强制用 eager attention

echo ""
echo "============================================================"
echo "  训练完成！"
echo "  模型: $OUTPUT_DIR"
echo "============================================================"
