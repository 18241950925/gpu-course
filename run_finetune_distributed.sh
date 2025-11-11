#!/bin/bash
# 分布式训练启动脚本 - 支持单卡和多卡 DDP 训练（使用 accelerate + nohup）

# 设置环境变量
export HF_HOME=./hf_cache
export TRANSFORMERS_CACHE=./hf_cache

if [ -f "$HOME/unsloth_env/bin/activate" ]; then
    echo "激活虚拟环境 unsloth_env..."
    source "$HOME/unsloth_env/bin/activate"
else
    echo "警告：未找到 unsloth_env/bin/activate。"
    echo "请确保您已经创建了名为 'unsloth_env' 的虚拟环境。"
    exit 1
fi

# 检查 accelerate 是否已安装
if ! python -c "import accelerate" 2>/dev/null; then
    echo "未检测到 accelerate，正在安装..."
    pip install accelerate -q
fi

echo "开始使用 accelerate 进行分布式微调 Mistral-7B 模型（后台运行）..."
echo "日志将输出到: $(pwd)/finetune.log"
echo "使用 'tail -f finetune.log' 查看实时日志"
echo "使用 'ps aux | grep medical_llm_finetune' 查看进程状态"

# 使用 nohup 启动分布式训练，将输出重定向到 finetune.log
# --multi_gpu: 启用多 GPU 支持
# --num_processes: 使用所有可用 GPU
# nohup: 忽略挂断信号（SIGHUP），即使终端关闭也继续运行
# > finetune.log 2>&1: 将 stdout 和 stderr 都重定向到 finetune.log
# &: 后台运行
nohup accelerate launch \
    --multi_gpu \
    --num_processes=$(nvidia-smi --list-gpus | wc -l) \
    medical_llm_finetune.py \
    --model_type mistral_7b \
    --dataset_path RJUA-QA-V1 \
    --output_dir outputs/mistral-7b-rjua-qa-ddp \
    --lora_rank 8 \
    --learning_rate 2e-4 \
    --per_device_train_batch_size 4 \
    --gradient_accumulation_steps 4 \
    --max_steps 1000 \
    --max_seq_length 1024 \
    --load_in_4bit \
    --do_train \
    --do_eval \
    > finetune.log 2>&1 &

# 获取后台进程的 PID
TRAIN_PID=$!
echo "训练已在后台启动，进程 PID: $TRAIN_PID"
echo "进程 PID 已保存到: finetune.pid"
echo $TRAIN_PID > finetune.pid

echo ""
echo "====== 有用的命令 ======"
echo "查看实时日志: tail -f finetune.log"
echo "查看进程状态: ps -p $TRAIN_PID -f"
echo "停止训练: kill $TRAIN_PID"
echo "查看 GPU 使用: watch -n1 nvidia-smi"
echo "======================="
