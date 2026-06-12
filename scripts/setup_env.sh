#!/bin/bash
# ==============================================================================
# 环境安装脚本 - 一键安装所有依赖
# ==============================================================================

set -e

echo "============================================================"
echo "  自动驾驶多模态微调 - 环境安装"
echo "============================================================"

# 1. 创建 conda 环境
echo "[1/5] 创建 conda 环境..."
if conda env list | grep -q "qwen_vl"; then
    echo "  环境 qwen_vl 已存在，跳过创建"
else
    conda create -n qwen_vl python=3.10 -y
    echo "  环境创建完成"
fi

# 激活环境
eval "$(conda shell.bash hook)"
conda activate qwen_vl

# 2. 安装 PyTorch（CUDA 12.1）
echo "[2/5] 安装 PyTorch..."
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# 3. 安装核心依赖
echo "[3/5] 安装核心依赖..."
pip install transformers>=4.45.0
pip install accelerate
pip install peft>=0.12.0
pip install datasets
pip install decord  # 视频解码
pip install qwen-vl-utils  # Qwen-VL 工具
pip install Pillow
pip install scikit-learn
pip install matplotlib

# 4. 安装微调框架（二选一或都装）
echo "[4/5] 安装微调框架..."

# 方案A: ms-swift（推荐，阿里官方）
pip install ms-swift

# 方案B: LLaMA-Factory（备选）
# git clone https://github.com/hiyouga/LLaMA-Factory.git /tmp/LLaMA-Factory
# cd /tmp/LLaMA-Factory && pip install -e . && cd -

# 5. 安装 flash-attention（加速推理/训练，可选）
echo "[5/5] 安装 flash-attention（可选，安装失败不影响使用）..."
echo "  [INFO] 不安装 flash-attn，使用 eager attention（功能一致，速度稍慢）"

echo ""
echo "============================================================"
echo "  环境安装完成！"
echo "============================================================"
echo ""
echo "  使用方法:"
echo "    conda activate qwen_vl"
echo "    bash scripts/run_all.sh"
echo ""
