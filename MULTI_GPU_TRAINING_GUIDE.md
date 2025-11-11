# 多卡分布式训练指南（Mistral-7B + LoRA）

## 快速开始（推荐方式）

### 方式 1：使用 accelerate launch（最简单，推荐）

```bash
# 第一次运行前，初始化 accelerate 配置（可选，使用默认自动检测）
accelerate config

# 运行分布式训练脚本
bash ./run_finetune_distributed.sh
```

**预期效果**：
- 自动检测可用 GPU 数量（4 张 V100）
- 使用 DDP 将数据分散到 4 张 GPU
- 每张 GPU 处理 batch_size=4，有效 batch_size=16（4 GPU × 4 batch）
- 训练时间约 **1 小时**（相比单卡 4 小时，加速 4 倍）

---

### 方式 2：手动使用 torchrun（低级控制）

```bash
# 激活虚拟环境后运行
export HF_HOME=./hf_cache
export TRANSFORMERS_CACHE=./hf_cache

torchrun --nproc_per_node=4 medical_llm_finetune.py \
    --model_type mistral_7b \
    --dataset_path RJUA-QA-V1 \
    --output_dir outputs/mistral-7b-rjua-qa-ddp \
    --lora_rank 8 \
    --learning_rate 2e-4 \
    --per_device_train_batch_size 4 \
    --gradient_accumulation_steps 4 \
    --max_steps 1000 \
    --load_in_4bit \
    --do_train \
    --do_eval
```

---

## 关键改动说明

### 1. **移除 device_map="auto"（核心修复）**
   - **原问题**：device_map="auto" 会自动将模型分片到多个 GPU（model parallelism），但 LoRA 适配器和输入数据可能落在不同 GPU 上 → 张量混合设备错误
   - **新方案**：移除 device_map="auto"，改用 device_map=None
   - **结果**：模型加载到单一设备（由 DDP 或指定），LoRA 适配器与模型在同一设备，避免混合

### 2. **DDP 环境检测和设备同步**
   - 代码检测 LOCAL_RANK 环境变量（由 accelerate/torchrun 自动设置）
   - 将模型和所有参数显式移动到 f"cuda:{local_rank}" 或 cuda:0
   - 确保 LoRA 参数与 base model 在同一设备

### 3. **使用 accelerate launch 或 torchrun**
   - 自动处理分布式初始化、数据分片、梯度同步
   - 无需手动改代码中的分布式逻辑（Trainer 会自动识别环境）

---

## 性能预期

| 配置 | 单卡 GPU0 | 4卡 DDP |
|------|---------|--------|
| **Batch Size** | 4 | 4×4=16 |
| **有效学习率** | 2e-4 | 2e-4（DDP 自动调整） |
| **估计时间** | ~4 小时 | ~1 小时 |
| **显存占用/GPU** | 20GB | 8-10GB |
| **加速倍数** | 1× | ~3.5-4× |

---

## 故障排查

### 问题 1：CUDA Out of Memory（显存不足）
- **症状**：RuntimeError: CUDA out of memory
- **解决**：
  ```bash
  # 减少 batch size
  bash ./run_finetune_distributed.sh --per_device_train_batch_size 2
  
  # 或增加梯度累积（保持有效 batch size）
  --gradient_accumulation_steps 8  # 2×4×8=64 有效 batch
  ```

### 问题 2：张量设备不匹配（cuda:3 vs cuda:0）
- **症状**：RuntimeError: Expected all tensors to be on the same device
- **原因**：accelerate 未正确初始化或 device_map 仍为 "auto"
- **解决**：
  - 确认 `create_model_and_tokenizer` 中 device_map=None（已修复）
  - 重新运行 `accelerate config` 并选择多 GPU 选项
  - 或直接用 `torchrun` 替代 `accelerate launch`

### 问题 3：多卡间梯度不同步
- **症状**：训练过程中 loss 不下降或出现 NaN
- **解决**：
  - 确保所有进程看到相同数据：使用 DataLoader 的 sampler=DistributedSampler（Trainer 自动处理）
  - 检查 seed 一致性（code 中已 seed=42）
  - 如需调试，启用 PYTORCH_DISTRIBUTED_DEBUG=DETAIL

### 问题 4：某个 GPU 使用率为 0%
- **症状**：nvidia-smi 显示某些 GPU 的 GPU-util 为 0%
- **原因**：通常是 DDP 初始化问题或进程未分配到该 GPU
- **解决**：
  ```bash
  # 显式指定 GPU 列表
  CUDA_VISIBLE_DEVICES=0,1,2,3 bash ./run_finetune_distributed.sh
  ```

---

## 高级选项

### 启用 Gradient Checkpointing（减少显存，增加计算）
在 `TrainingArguments` 中添加：
```python
gradient_checkpointing=True,  # 权衡：显存↓ 速度↓
```

### 启用 Flash Attention 2（加速 attention 计算，需要 CUDA>=11.6）
```bash
pip install flash-attn  # 可选优化
```

### 分布式评估（多卡同时评估）
- 当前代码在 rank 0（主进程）上评估；若需多卡评估，需配置 eval 策略
- 简单方案：仅在 rank 0 上做 eval，减少 I/O

---

## 回滚到单卡

如果需要回到单卡训练（调试或资源限制）：
```bash
# 单卡运行原始脚本
bash ./run_finetune.sh
```

---

## 总结

使用 **`accelerate launch + device_map=None + DDP`** 的方案能：
- ✅ 自动处理多卡分布式训练复杂度
- ✅ 避免张量设备混合的 CUDA 错误
- ✅ 4 倍加速（4 卡到 1 卡时间比）
- ✅ 保持单卡 codepath 兼容（无需分支逻辑）

**推荐运行命令**（复制粘贴即可）：
```bash
bash ./run_finetune_distributed.sh
```
