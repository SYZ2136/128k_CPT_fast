#!/bin/bash -l
#SBATCH -J train_128k_entropylong
#SBATCH -N 1
#SBATCH --output=slurm/%x-%j.out
#SBATCH --gres=gpu:8
#SBATCH --mem=400G
#SBATCH -c 32

# Continue pre-training of Qwen2.5-3B on entropylong 128K data.
# All Llama-specific paths have been removed; the modeling stack is strictly Qwen2.

# Activate user-prepared environment
source /root/paddlejob/workspace/env_run/zhangsuyu/envs/prolong_env/bin/activate

# Continue pre-training base model
model=${MODEL:-/root/paddlejob/workspace/env_run/zhangsuyu/models/Qwen2.5-3B}
# Point to the base dir of the entropylong 128K data
dataset=${DATASET:-"/root/paddlejob/workspace/env_run/zhangsuyu/data/longdoc_exp_data/datasets/entropylong_128k"}

# Domains under the dataset root: cosmopedia (4 parts) + fineweb (4 parts)
# cosmopedia : fineweb = 1 : 1, each type's 4 parts equally split (each @0.125)
domains=(
    cosmopedia_part1_mds@0.125
    cosmopedia_part2_mds@0.125
    cosmopedia_part3_mds@0.125
    cosmopedia_part4_mds@0.125
    fineweb_part1_mds@0.125
    fineweb_part2_mds@0.125
    fineweb_part3_mds@0.125
    fineweb_part4_mds@0.125
)
domains_name=EntropyLong128K


bsz=${BSZ:-64} # global sequences / step (= 64 * 128K ≈ 8.39M tokens / step)
seq_per_device=${SEQ:-8} # per-device train batch size (sequences each rank holds before SP split)
sp=${SP:-8} # sequence parallel size (Ulysses); colleague's real config
lr=${LR:-8e-6}
# 4B tokens / (64 * 131072 = 8,388,608) -> 477 steps (4.001B, smallest int >= 4B)
steps=${STEPS:-477}
save_steps=${SAVE:-50}
warmup=${WARMUP:-0.1}
suffix=${SUFFIX:-""} # for model saving name


run_name="lcft_$(basename $model)_$(basename $dataset)_${domains_name}_bsz${bsz}_steps${steps}_lr${lr}_warmup${warmup}${suffix}"
out_dir="checkpoints/$run_name"

if [ -z "$CUDA_VISIBLE_DEVICES" ]; then
    num_gpus=$(nvidia-smi -L | wc -l)
else
    num_gpus=$(jq -n "[$CUDA_VISIBLE_DEVICES] | length")
fi
num_gpus=${NUM_GPUS:-$num_gpus}

# Single-node training
num_nodes=${NUM_NODES:-1}

# Gradient accumulation with sequence parallelism:
# DP world size = num_gpus / sp / num_nodes (each SP group consumes one sample
# collectively, splitting it along the sequence dim).
# accu = global_bsz / per_device_bsz / DP
# colleague's real config: 64 / 8 / (8/8/1) = 8.
dp=$(( num_gpus / sp / num_nodes ))
if [ $dp -lt 1 ]; then dp=1; fi
accu=$(( bsz / seq_per_device / dp ))


# [0] Disable
# [1] FULL_SHARD (shards optimizer states, gradients and parameters),
# [2] SHARD_GRAD_OP (shards optimizer states and gradients),
# [3] NO_SHARD (DDP),
# [4] HYBRID_SHARD,
# [5] HYBRID_SHARD_ZERO2.
# Align with colleague's real config: AUTO_WRAP only, default sharding strategy
# (FULL_SHARD); their training_args.bin shows fsdp=[AUTO_WRAP] with no explicit
# sharding_strategy, and our prior log confirms FULL_SHARD is what actually
# applied at runtime regardless of the FSDP_SHARDING_STRATEGY env.
fsdp=${FSDP:-"1"}
gc=${GC:-"1"}

# Liger-Kernel fused linear cross entropy avoids materializing the 152K-vocab
# logits tensor; with that path, in-script logit chunking is unnecessary.

mkdir -p $out_dir
nvidia-smi

master_port=$(comm -23 <(seq 49152 65535 | sort) <(ss -Htan | awk '{print $4}' | cut -d':' -f2 | sort -u) | shuf | head -n 1)

# Launch via torchrun (single node)
header="torchrun \
--rdzv-backend=c10d \
--rdzv-endpoint=localhost:$master_port \
--nnodes=$num_nodes \
--nproc-per-node=$num_gpus \
-m training.train_language_model"

echo "num_nodes=${num_nodes} master_port=${master_port} num_gpus=${num_gpus}"

export OMP_NUM_THREADS=$num_gpus
export WANDB_PROJECT="prolong"
export WANDB_DIR=$out_dir
export WANDB_MODE="offline" # We turn off wandb online sync by default
export TOKENIZERS_PARALLELISM=true
# Compute logits in blocks of 2048 tokens (gradient-checkpointed per-block)
# to avoid materializing the full [N, vocab] logits at 128K context. Aligned
# with colleague's real config.
export LOGIT_BLOCK_SIZE=2048


base_arguments=(
    --report_to wandb
    --do_train

    --model_name $model
    --tokenizer_name $model

    --run_name $run_name
    --output_dir $out_dir
    --config_overrides_json "$overrides"
    --gradient_accumulation_steps $accu
    --per_device_train_batch_size $seq_per_device
    --per_device_eval_batch_size $seq_per_device

    --bf16
    --learning_rate $lr
    --min_lr_ratio 0.1
    --lr_scheduler_type cosine
    --max_grad_norm 1.0
    --adam_beta1 0.9
    --adam_beta2 0.95
    --weight_decay 0.1
    --warmup_ratio $warmup
    --optim adamw_torch

    --logging_steps 1
    --log_level info

    --max_steps $steps
    --save_steps $save_steps
    --save_total_limit 3
    --dataloader_num_workers 1
    --dataloader_pin_memory true

    --disable_tqdm true
    --use_fast_tokenizer false
    --remove_unused_columns false
    --ddp_find_unused_parameters false

    --per_device_max_tokens 131072

    # Sequence parallelism (Ulysses-style all2all attention) aligned with
    # colleague's real config: SP=8 splits each 128K sequence across all 8
    # ranks of the SP group, so per-rank attention shrinks from (128K)^2 to
    # (16K)^2 — the dominant cost saving at 128K context.
    --seq_parallel_size $sp
    --cuda_empty_cache

    # --torch_compile  # disabled: incompatible with flash_attn_varlen_func — Dynamo
    # passes softmax_scale as a 0-dim FakeTensor, but flash-attn's op schema requires
    # a Python float. Without compile we still get DP=8 + FSDP=2 + GC=0 speedup.
    --config_overrides "rope_theta=16000000,max_position_embeddings=131072"
)



if [ $fsdp -ne 0 ]; then
    export FSDP_SHARDING_STRATEGY=$fsdp
    base_arguments+=( --fsdp "auto_wrap" )
    # [1] FULL_STATE_DICT, [2] LOCAL_STATE_DICT, [3] SHARDED_STATE_DICT
    export FSDP_STATE_DICT_TYPE="FULL_STATE_DICT"
fi

if [ $gc -ne 0 ]; then
    base_arguments+=( --gradient_checkpointing )
fi

base_arguments+=( --tokenized_mds_train )
for domain in "${domains[@]}"; do
    base_arguments+=( $dataset/$domain )
done

base_arguments+=( $@ )

echo command: "${header} ${base_arguments[@]}"
${header} "${base_arguments[@]}" 2>&1 | tee -a $out_dir/log.out
