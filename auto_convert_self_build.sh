#!/bin/bash
# 等待采样进程完成
while kill -0 3214117 2>/dev/null; do sleep 30; done
echo "采样完成，开始MDS转换..." >> /root/paddlejob/workspace/env_run/prolong/sampling_self_build_nextlong_5b.log
PYTHONPATH="" /root/paddlejob/workspace/env_run/prolong/prolong_env/bin/python3.10 \
    /root/paddlejob/workspace/env_run/prolong/convert_assembled_128k_to_mds.py \
    --input_jsonl /root/paddlejob/workspace/env_run/prolong/datasets/self_build_nextlong_5b.jsonl \
    --output_dir /root/paddlejob/workspace/env_run/prolong/datasets/self_build_nextlong_5b_mds \
    --tokenizer /root/paddlejob/workspace/env_run/prolong/models/Meta-Llama-3-8B-Instruct \
    --max_length 131072 \
    --min_length 0 \
    >> /root/paddlejob/workspace/env_run/prolong/sampling_self_build_nextlong_5b.log 2>&1
echo "MDS转换完成" >> /root/paddlejob/workspace/env_run/prolong/sampling_self_build_nextlong_5b.log
