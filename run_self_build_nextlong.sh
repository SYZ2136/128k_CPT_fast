#!/bin/bash
PYTHONPATH="" /root/paddlejob/workspace/env_run/prolong/prolong_env/bin/python3.10 \
    /root/paddlejob/workspace/env_run/prolong/sample_data_to_5b.py \
    --input_dir /root/paddlejob/workspace/env_run/prolong/datasets/self_build_nextlong/ \
    --output_file /root/paddlejob/workspace/env_run/prolong/datasets/self_build_nextlong_5b.jsonl \
    --target_tokens 5000000000 \
    --tokenizer /root/paddlejob/workspace/env_run/prolong/models/Meta-Llama-3-8B-Instruct \
    --text_field text \
    --batch_files 2

echo "采样完成，开始MDS转换..."
PYTHONPATH="" /root/paddlejob/workspace/env_run/prolong/prolong_env/bin/python3.10 \
    /root/paddlejob/workspace/env_run/prolong/convert_assembled_128k_to_mds.py \
    --input_jsonl /root/paddlejob/workspace/env_run/prolong/datasets/self_build_nextlong_5b.jsonl \
    --output_dir /root/paddlejob/workspace/env_run/prolong/datasets/self_build_nextlong_5b_mds \
    --tokenizer /root/paddlejob/workspace/env_run/prolong/models/Meta-Llama-3-8B-Instruct \
    --max_length 131072 \
    --min_length 0

echo "全部完成"
