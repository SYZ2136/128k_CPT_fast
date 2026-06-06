#!/bin/bash
set -e

SCP_PID=$1
DATASETS="/root/paddlejob/workspace/env_run/prolong/datasets"
JSONL="${DATASETS}/self_build_nextlong_5b.jsonl"
MDS_DIR="${DATASETS}/self_build_nextlong_5b_mds"
TOKENIZER="/root/paddlejob/workspace/env_run/prolong/models/Meta-Llama-3-8B-Instruct"
PYTHON="/root/paddlejob/workspace/env_run/prolong/prolong_env/bin/python3.10"
SCRIPTS="/root/paddlejob/workspace/env_run/prolong"

# 1. 等待SCP完成
if [ -n "$SCP_PID" ]; then
    echo "等待SCP进程 $SCP_PID 完成..."
    while kill -0 $SCP_PID 2>/dev/null; do sleep 10; done
    echo "SCP完成"
fi

ls -lh ${DATASETS}/self_build_nextlong/

# 2. 合并两个JSONL为一个临时输入目录（sample_data_to_5b.py需要目录）
echo "开始采样..."
PYTHONPATH="" $PYTHON ${SCRIPTS}/sample_data_to_5b.py \
    --input_dir "${DATASETS}/self_build_nextlong/" \
    --output_file "$JSONL" \
    --target_tokens 5000000000 \
    --tokenizer "$TOKENIZER" \
    --batch_files 2

echo "采样完成，开始MDS转换..."

# 3. 转MDS
PYTHONPATH="" $PYTHON ${SCRIPTS}/convert_assembled_128k_to_mds.py \
    --input_jsonl "$JSONL" \
    --output_dir "$MDS_DIR" \
    --tokenizer "$TOKENIZER" \
    --max_length 131072 \
    --min_length 0

echo "全部完成"
