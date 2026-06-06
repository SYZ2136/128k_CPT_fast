#!/bin/bash
SAMPLING_PID=$1
JSONL="/root/paddlejob/workspace/env_run/prolong/datasets/longmit_10000200020132_856_5b.jsonl"
MDS_DIR="/root/paddlejob/workspace/env_run/prolong/datasets/longmit_10000200020132_856_5b_mds"
LOG="/root/paddlejob/workspace/env_run/prolong/convert_longmit_5b_mds.log"

echo "等待采样进程 $SAMPLING_PID 完成..."
while kill -0 $SAMPLING_PID 2>/dev/null; do sleep 30; done
echo "采样完成，开始MDS转换..."

PYTHONPATH="" /root/paddlejob/workspace/env_run/prolong/prolong_env/bin/python3.10 \
    /root/paddlejob/workspace/env_run/prolong/convert_assembled_128k_to_mds.py \
    --input_jsonl "$JSONL" \
    --output_dir "$MDS_DIR" \
    --tokenizer "/root/paddlejob/workspace/env_run/prolong/models/Meta-Llama-3-8B-Instruct" \
    --max_length 131072 \
    --min_length 0 \
    > "$LOG" 2>&1

echo "MDS转换完成"
