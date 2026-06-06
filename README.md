# 128k_CPT_fast

## EntropyLong 单机 8 卡 训练记录

启动脚本：`train_128k_entropylong.sh`

### 硬件 & 并行
- 1 节点 × 8 GPU（A800）
- 序列并行 SP=8（Ulysses all2all）
- FSDP FULL_SHARD + auto_wrap，gradient checkpointing 开启
- 精度：bf16

### 模型 & 数据
- Base model：`Qwen2.5-3B`（rope_theta=16,000,000，max_position_embeddings=131,072）
- 数据集：`entropylong_128k`，cosmopedia : fineweb = 1:1，每类 4 份各 0.125
- 序列长度：128K（131,072 tokens/seq）

### Batch & 优化器
- global batch size：64 seq/step ≈ 8.39M tokens/step
- per_device_train_batch_size：8；DP=1；gradient_accumulation_steps=8
- 优化器：AdamW（β1=0.9, β2=0.95, wd=0.1），max_grad_norm=1.0
- lr：8e-6，cosine，warmup_ratio=0.1，min_lr_ratio=0.1

### 训练量 & 耗时
- max_steps：477
- num_input_tokens_seen：4,001,366,016（≈ 4.0B tokens）
- train_runtime：39,181 s ≈ **10h53m**
- 吞吐：≈ 6.23 samples/s，≈ 100K tokens/s
- 终态 train_loss：4.676
