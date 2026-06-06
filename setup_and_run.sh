#!/bin/bash
# ProLong 一键恢复和运行脚本
# 用法: bash setup_and_run.sh

set -e

# ================= 配置区 =================
CODE_TAR="ProLong_code.tar.gz"
ENV_TAR="prolong_env.tar.gz"
ENV_DIR="prolong_env"
# ==========================================

echo "========================================="
echo "ProLong 环境一键恢复脚本"
echo "========================================="
echo ""

# 1. 解压代码
echo "[1/4] 解压代码..."
if [ -f "$CODE_TAR" ]; then
    tar -xzf "$CODE_TAR"
    echo "✓ 代码解压完成"
else
    echo "✗ 错误: 未找到 $CODE_TAR"
    exit 1
fi
echo ""

# 2. 解压环境
echo "[2/4] 解压conda环境..."
if [ -f "$ENV_TAR" ]; then
    if [ ! -d "$ENV_DIR" ]; then
        mkdir -p "$ENV_DIR"
    fi
    tar -xzf "$ENV_TAR" -C "$ENV_DIR"
    echo "✓ 环境解压完成"
else
    echo "✗ 错误: 未找到 $ENV_TAR"
    exit 1
fi
echo ""

# 3. 激活环境
echo "[3/4] 激活环境..."
source "$ENV_DIR/bin/activate"
echo "✓ 环境已激活"
echo "Python: $(python --version)"
echo ""

# 4. 设置环境变量
echo "[4/4] 设置环境变量..."
export LOGIT_BLOCK_SIZE=2048
export TOKENIZERS_PARALLELISM=true
export HF_TOKEN="huggingface token"  
echo "✓ 环境变量已设置"
echo ""

# 5. 显示可用命令
echo "========================================="
echo "环境恢复完成！"
echo "========================================="
echo ""
echo "可用训练脚本:"
echo "  bash train_128K.sh     # 128K 上下文训练"
echo "  bash train_512K.sh    # 512K 上下文训练"
echo "  bash train_64K.sh     # 64K 上下文训练"
echo ""
echo "可自定义参数:"
echo "  MODEL=Qwen/Qwen3-1.7B bash train_128K.sh"
echo "  DATASET=/path/to/data bash train_128K.sh"
echo "  BSZ=128 LR=5e-6 bash train_128K.sh"
echo ""
echo "或直接运行 (使用默认参数):"
echo "========================================="

# 如果带参数运行，直接执行训练
if [ $# -gt 0 ]; then
    echo "执行命令: $@"
    exec "$@"
else
    echo "不带参数运行，默认执行 train_128K.sh"
    echo "========================================="
    exec bash train_128K.sh
fi
