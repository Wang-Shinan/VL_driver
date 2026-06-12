#!/bin/bash
# ==============================================================================
# AutoDL 一键部署脚本
# 在 AutoDL 实例上运行此脚本，自动完成环境安装+模型下载+数据准备
# ==============================================================================

set -e

echo "============================================================"
echo "  AutoDL 自动驾驶多模态微调 - 一键部署"
echo "============================================================"

# ==================== 路径配置 ====================
WORK_DIR="/root/autodl-tmp/autodrive-multimodal"
MODEL_CACHE="/root/autodl-tmp/model_cache"
DATA_DIR="$WORK_DIR/data"

# ==================== Step 1: 系统环境 ====================
echo ""
echo "[1/5] 检查系统环境..."

# AutoDL 通常预装了 conda 和基础 Python
# 检查 CUDA
if command -v nvidia-smi &> /dev/null; then
    GPU_INFO=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo "Unknown")
    echo "  GPU: $GPU_INFO"
else
    echo "  [WARN] 未检测到 GPU，请确认选择了 GPU 实例"
fi

echo "  Python: $(python3 --version 2>/dev/null || echo 'not found')"
echo "  Conda: $(conda --version 2>/dev/null || echo 'not found')"

# ==================== Step 2: 安装依赖 ====================
echo ""
echo "[2/5] 安装 Python 依赖..."

# 创建虚拟环境（如果不存在）
if ! conda env list 2>/dev/null | grep -q "qwen_vl"; then
    conda create -n qwen_vl python=3.10 -y
fi

eval "$(conda shell.bash hook)"
conda activate qwen_vl

# 安装 PyTorch（AutoDL 通常预装，确保版本兼容）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121 2>/dev/null || \
    echo "  PyTorch 已安装或安装失败（不影响后续）"

# 核心依赖
pip install -U transformers>=4.45.0
pip install accelerate
pip install peft>=0.12.0
pip install datasets
pip install decord
pip install qwen-vl-utils
pip install Pillow scikit-learn matplotlib

# ms-swift（推荐训练框架）
pip install ms-swift

# 不安装 flash-attn（RTX 5090 需要预编译 wheel，直接跳过，用 eager attention 兼容）
# flash-attn 在 Qwen2.5-VL 上是可选加速，eager attention 完全兼容，功能一致
echo "  [INFO] 不安装 flash-attn，使用 eager attention（功能一致，速度稍慢）"

# ==================== Step 3: 下载模型 ====================
echo ""
echo "[3/5] 下载 Qwen2.5-VL 模型..."

mkdir -p "$MODEL_CACHE"

# 方案A: 使用 ModelScope（国内快，推荐）
if ! [ -d "$MODEL_CACHE/Qwen2.5-VL-7B-Instruct" ]; then
    echo "  使用 ModelScope 下载 Qwen2.5-VL-7B-Instruct..."
    pip install modelscope -U
    python3 -c "
from modelscope import snapshot_download
model_dir = snapshot_download(
    'Qwen/Qwen2.5-VL-7B-Instruct',
    cache_dir='$MODEL_CACHE',
)
print(f'模型下载到: {model_dir}')
"
    # 重命名为统一路径
    if [ -d "$MODEL_CACHE/Qwen/Qwen2___5-VL-7B-Instruct" ]; then
        mv "$MODEL_CACHE/Qwen/Qwen2___5-VL-7B-Instruct" "$MODEL_CACHE/Qwen2.5-VL-7B-Instruct" 2>/dev/null || true
    fi
else
    echo "  模型已存在，跳过下载"
fi

# ==================== Step 4: 准备数据 ====================
echo ""
echo "[4/5] 准备数据..."

mkdir -p "$WORK_DIR/scripts"
mkdir -p "$DATA_DIR"

# 检查是否已上传数据
if [ -f "$DATA_DIR/q6/q6_train.json" ]; then
    echo "  数据已存在，跳过"
else
    echo "  数据文件不存在，需要从本机上传！"
    echo ""
    echo "  请在本地 Mac 上执行以下命令上传数据："
    echo "  ------------------------------------------"
    echo "  scp -r ~/Desktop/autodrive-multimodal/data/* root@<AutoDL-IP>:$DATA_DIR/"
    echo "  scp -r ~/Desktop/autodrive-multimodal/scripts/* root@<AutoDL-IP>:$WORK_DIR/scripts/"
    echo "  ------------------------------------------"
    echo ""
    echo "  或者使用 AutoDL 的 JupyterLab 上传功能"
    echo ""
    read -p "  数据已上传？按回车继续..."
fi

# ==================== Step 5: 验证 ====================
echo ""
echo "[5/5] 验证环境..."

python3 -c "
import torch
print(f'PyTorch: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU: {torch.cuda.get_device_name(0)}')
    print(f'GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB')
import transformers
print(f'Transformers: {transformers.__version__}')
try:
    import swift
    print(f'ms-swift: installed')
except:
    print(f'ms-swift: NOT installed')
try:
    import peft
    print(f'PEFT: {peft.__version__}')
except:
    print(f'PEFT: NOT installed')
"

echo ""
echo "============================================================"
echo "  环境部署完成！"
echo "============================================================"
echo ""
echo "  下一步:"
echo "    conda activate qwen_vl"
echo "    cd $WORK_DIR"
echo "    bash scripts/autodl_train.sh"
echo ""
