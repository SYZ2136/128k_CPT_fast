#!/bin/bash
# 训练 finepdf_packed_128K_4Mstep (本机 10.52.100.15)
# 数据: finepdfs_1000010000075800000_1_5b_packed_128k_mds
# 配置: grad_accum=32, max_steps=1200, 与其他机器统一

export PATH="/root/paddlejob/workspace/env_run/prolong/prolong_env/bin:$PATH"
export PYTHONPATH="/root/paddlejob/workspace/env_run/prolong"
export LOGIT_BLOCK_SIZE=2048
export WANDB_PROJECT="prolong"
export WANDB_MODE="offline"
export TOKENIZERS_PARALLELISM=true
export OMP_NUM_THREADS=8
export FSDP_SHARDING_STRATEGY=1
export FSDP_STATE_DICT_TYPE="FULL_STATE_DICT"

cd /root/paddlejob/workspace/env_run/prolong

RUN_NAME="lcft_finepdf_packed_128K_4Mstep"
mkdir -p checkpoints/${RUN_NAME}
export WANDB_DIR=checkpoints/${RUN_NAME}

nohup torchrun \
    --rdzv-backend=c10d --rdzv-endpoint=localhost:55461 --nnodes=1 --nproc-per-node=8 \
    -m training.train_language_model \
    --report_to wandb --do_train \
    --model_name /root/paddlejob/workspace/env_run/prolong/models/Meta-Llama-3-8B-Instruct \
    --tokenizer_name /root/paddlejob/workspace/env_run/prolong/models/Meta-Llama-3-8B-Instruct \
    --run_name ${RUN_NAME} \
    --output_dir checkpoints/${RUN_NAME} \
    --gradient_accumulation_steps 32 \
    --per_device_train_batch_size 1 --per_device_eval_batch_size 1 \
    --bf16 --learning_rate 8e-6 --min_lr_ratio 0.1 --lr_scheduler_type cosine \
    --max_grad_norm 1.0 --adam_beta1 0.9 --adam_beta2 0.95 --weight_decay 0.1 \
    --warmup_ratio 0.1 --optim adamw_torch \
    --logging_steps 1 --log_level info --max_steps 1200 --save_steps 100 \
    --dataloader_num_workers 1 --disable_tqdm true --use_fast_tokenizer false \
    --remove_unused_columns false --ddp_find_unused_parameters false \
    --per_device_max_tokens 131072 --cuda_empty_cache \
    --config_overrides rope_theta=16000000 \
    --seq_parallel_size 8 --fsdp auto_wrap --gradient_checkpointing \
    --tokenized_mds_train datasets/finepdfs_1000010000075800000_1_5b_packed_128k_mds@1.0 \
    > checkpoints/${RUN_NAME}/log.out 2>&1 &

echo "Training started with PID: $!"
echo "Log: checkpoints/${RUN_NAME}/log.out"
