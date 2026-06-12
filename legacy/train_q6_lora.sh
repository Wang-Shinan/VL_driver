#!/bin/bash
# ==============================================================================
# Qwen2.5-VL-7B-Instruct LoRA 微调脚本 - q6 行为决策任务
# 使用 ms-swift 框架
# ==============================================================================

set -e

# ==================== 配置区 ====================
MODEL_NAME="Qwen/Qwen2.5-VL-7B-Instruct"
DATASET_DIR="$HOME/Desktop/autodrive-multimodal/data/q6"
OUTPUT_DIR="$HOME/Desktop/autodrive-multimodal/output/qwen25vl-7b-q6-lora"

# LoRA 参数
LORA_RANK=64
LORA_ALPHA=128
LORA_TARGET="all"

# 训练参数
NUM_EPOCHS=3
BATCH_SIZE=1
GRAD_ACCUM=8
LEARNING_RATE=1e-4
WARMUP_RATIO=0.05
MAX_LENGTH=2048

# 视觉参数
MAX_PIXELS=1003520   # 约 1280x784

# ==================== 环境检查 ====================
echo "========================================"
echo "  Qwen2.5-VL LoRA 微调 - q6 行为决策"
echo "========================================"
echo "模型: $MODEL_NAME"
echo "数据: $DATASET_DIR"
echo "输出: $OUTPUT_DIR"
echo "LoRA: rank=$LORA_RANK, alpha=$LORA_ALPHA"
echo "========================================"

# 检查 ms-swift 是否安装
if ! python3 -c "import swift" 2>/dev/null; then
    echo "[ERROR] ms-swift 未安装，请运行: pip install ms-swift"
    exit 1
fi

# 检查 GPU
if ! python3 -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
    echo "[WARN] 未检测到 GPU，如果确认有 GPU 请检查 CUDA 安装"
    echo "继续执行可能会使用 CPU（非常慢）..."
fi

# ==================== 准备数据集注册 ====================
# ms-swift 使用 --dataset 参数时需要注册数据集
# 或者直接使用 --dataset_path 指定数据文件

TRAIN_FILE="$DATASET_DIR/q6_train.json"
VAL_FILE="$DATASET_DIR/q6_val.json"

if [ ! -f "$TRAIN_FILE" ]; then
    echo "[ERROR] 训练数据不存在: $TRAIN_FILE"
    echo "请先运行数据预处理: python scripts/prepare_data.py --task q6"
    exit 1
fi

# ==================== 开始训练 ====================
CUDA_VISIBLE_DEVICES=0 swift sft \
    --model "$MODEL_NAME" \
    --model_type qwen2_5_vl \
    --dataset_path "$TRAIN_FILE" \
    --val_dataset_path "$VAL_FILE" \
    --output_dir "$OUTPUT_DIR" \
    --num_train_epochs $NUM_EPOCHS \
    --per_device_train_batch_size $BATCH_SIZE \
    --gradient_accumulation_steps $GRAD_ACCUM \
    --learning_rate $LEARNING_RATE \
    --lora_rank $LORA_RANK \
    --lora_alpha $LORA_ALPHA \
    --lora_target_modules $LORA_TARGET \
    --max_length $MAX_LENGTH \
    --warmup_ratio $WARMUP_RATIO \
    --save_strategy epoch \
    --eval_strategy epoch \
    --bf16 true \
    --max_pixels $MAX_PIXELS \
    --report_to tensorboard \
    --logging_steps 10 \
    --save_total_limit 3 \
    --gradient_checkpointing true

echo ""
echo "[DONE] 训练完成！模型保存在: $OUTPUT_DIR"
echo "最佳模型: $OUTPUT_DIR/checkpoint-best"
