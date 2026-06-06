#!/bin/bash
# ProLong 一键迁移脚本
# 用法: bash migrate.sh [SERVER_IP]

set -e

# 配置
SERVER_IP=${1:-"tjdm-inf-sci-k8s-hzz1-he2ni7-0177.tjdm.baidu.com"}
PORT=8000
BASE_URL="http://${SERVER_IP}:${PORT}"
ENV_TAR="prolong_env.tar.gz"
CODE_TAR="ProLong_code.tar.gz"
MODEL_TAR="Qwen3-1.7B-Base.tar.gz"
SCRIPT="setup_and_run.sh"

echo "========================================="
echo "ProLong 一键迁移脚本"
echo "========================================="
echo "服务器: ${BASE_URL}"
echo ""

# 1. 检查工具
echo "[1/7] 检查下载工具..."
if ! command -v wget &> /dev/null && ! command -v curl &> /dev/null; then
    echo "✗ 错误: 需要 wget 或 curl"
    exit 1
fi
echo "✓ 工具检查完成"
echo ""

# 2. 下载文件
echo "[2/7] 下载文件..."

# 使用 wget 或 curl 下载
download_file() {
    local url=$1
    local file=$2

    if command -v wget &> /dev/null; then
        wget -c "$url" -O "$file"
    else
        curl -L -C - "$url" -o "$file"
    fi
}

download_file "${BASE_URL}/${CODE_TAR}" "$CODE_TAR"
download_file "${BASE_URL}/${ENV_TAR}" "$ENV_TAR"
download_file "${BASE_URL}/${MODEL_TAR}" "$MODEL_TAR"
download_file "${BASE_URL}/${SCRIPT}" "$SCRIPT"

chmod +x "$SCRIPT"
echo "✓ 文件下载完成"
echo ""

# 3. 解压代码
echo "[3/7] 解压代码..."
if [ -f "$CODE_TAR" ]; then
    tar -xzf "$CODE_TAR"
    echo "✓ 代码解压完成"
else
    echo "✗ 错误: 未找到 $CODE_TAR"
    exit 1
fi
echo ""

# 4. 解压环境
echo "[4/7] 解压conda环境..."
ENV_DIR="prolong_env"
if [ -f "$ENV_TAR" ]; then
    mkdir -p "$ENV_DIR"
    tar -xzf "$ENV_TAR" -C "$ENV_DIR"
    echo "✓ 环境解压完成"
else
    echo "✗ 错误: 未找到 $ENV_TAR"
    exit 1
fi
echo ""

# 5. 解压模型
echo "[5/7] 解压模型..."
HF_CACHE="${HOME}/.cache/huggingface/hub/models--Qwen--Qwen3-1.7B-Base"
if [ -f "$MODEL_TAR" ]; then
    mkdir -p "$HF_CACHE"
    tar -xzf "$MODEL_TAR" -C "$HF_CACHE"
    echo "✓ 模型解压完成"
else
    echo "✗ 警告: 未找到 $MODEL_TAR，将使用在线下载"
fi
echo ""

# 6. 激活环境
echo "[6/7] 激活环境..."
source "$ENV_DIR/bin/activate"
echo "✓ 环境已激活"
echo "Python: $(python --version)"
echo ""

# 7. 显示可用命令
echo "[7/7] 迁移完成！"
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
if [ $# -gt 1 ]; then
    shift
    echo "执行命令: $@"
    exec "$@"
else
    echo "不带参数运行，默认执行 train_128K.sh"
    echo "========================================="
    exec bash train_128K.sh
fi
