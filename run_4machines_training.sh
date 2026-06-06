#!/bin/bash
# 在4台空闲机器上启动训练
# 配置统一: grad_accum=32, max_steps=1200, lr=8e-6, warmup=0.1, rope_theta=16000000, seq_parallel=8

MACHINES=(
    "10.52.100.140|lcft_nextlong_opensource_128K_4Mstep|nextlong_opensource_1000010000033400000_1_5b_mds|55468"
    "10.52.101.18|lcft_longmit_128K_4Mstep|longmit_10000200020132_856_5b_mds|55469"
    "10.52.100.151|lcft_entropylong_128K_4Mstep|entropylong_128k|55470"
    "10.52.99.143|lcft_self_build_nextlong_128K_4Mstep|self_build_nextlong_5b_mds|55471"
)

for entry in "${MACHINES[@]}"; do
    IFS='|' read -r IP RUN_NAME DATA_DIR PORT <<< "$entry"
    echo "========================================="
    echo "启动 $RUN_NAME on $IP"
    echo "数据: $DATA_DIR"
    echo "========================================="

    ssh -o ConnectTimeout=10 -o StrictHostKeyChecking=no "$IP" "
        export PATH='/root/paddlejob/workspace/env_run/prolong/prolong/prolong_env/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin'
        export PYTHONPATH='/root/paddlejob/workspace/env_run/prolong/prolong'
        export LOGIT_BLOCK_SIZE=2048
        export WANDB_PROJECT='prolong'
        export WANDB_MODE='offline'
        export TOKENIZERS_PARALLELISM=true
        export OMP_NUM_THREADS=8
        export FSDP_SHARDING_STRATEGY=1
        export FSDP_STATE_DICT_TYPE='FULL_STATE_DICT'

        cd /root/paddlejob/workspace/env_run/prolong/prolong
        mkdir -p checkpoints/${RUN_NAME}
        export WANDB_DIR=checkpoints/${RUN_NAME}

        nohup torchrun \
            --rdzv-backend=c10d --rdzv-endpoint=localhost:${PORT} --nnodes=1 --nproc-per-node=8 \
            -m training.train_language_model \
            --report_to wandb --do_train \
            --model_name /root/paddlejob/workspace/env_run/prolong/prolong/models/Meta-Llama-3-8B-Instruct \
            --tokenizer_name /root/paddlejob/workspace/env_run/prolong/prolong/models/Meta-Llama-3-8B-Instruct \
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
            --tokenized_mds_train /root/paddlejob/workspace/env_run/prolong/datasets/${DATA_DIR}@1.0 \
            > checkpoints/${RUN_NAME}/log.out 2>&1 &

        echo \"PID: \$!\"
    " 2>&1

    echo ""
done

echo "全部启动完成"
