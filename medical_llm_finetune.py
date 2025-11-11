import os
import argparse
import json
import torch
# <--- MODIFIED: 导入 unsloth 核心功能
from unsloth import FastLanguageModel
from datasets import load_dataset, Dataset
from transformers import (
    AutoTokenizer,
    TrainingArguments,
    DataCollatorForSeq2Seq,
)
from trl import SFTTrainer
from unsloth import is_bfloat16_supported
# <--- MODIFIED: 移除 AutoModelForCausalLM, prepare_model_for_kbit_training
# <--- MODIFIED: PeftModel 和 LoraConfig 仍然需要
from peft import PeftModel, LoraConfig, get_peft_model, prepare_model_for_kbit_training
from evaluate import load
import numpy as np
from rouge import Rouge
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

# 设置日志
import logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# 确保中文分词正常工作
try:
    import nltk
    nltk.data.path.append("/tmp/nltk_data")
    nltk.download('punkt', quiet=True, download_dir="/tmp/nltk_data")
except Exception as e:
    logger.warning(f"下载nltk punkt失败: {e}，可能影响中文分词效果")

# 支持的模型列表（使用 Unsloth FastLanguageModel）
# 注：Unsloth 原生支持的模型效果最佳，推荐使用 Mistral 或 Llama
SUPPORTED_MODELS = {
    "llama2_7b": {
        "name": "meta-llama/Llama-2-7b-hf",
        "tokenizer_kwargs": {"trust_remote_code": False},
        "model_kwargs": {"trust_remote_code": False}
    },
    "mistral_7b": {
        "name": "mistralai/Mistral-7B-Instruct-v0.2",
        "tokenizer_kwargs": {"trust_remote_code": False},
        "model_kwargs": {"trust_remote_code": False}
    }
}

def parse_args():
    parser = argparse.ArgumentParser(description="基于RJUA-QA数据集微调医疗大模型")
    parser.add_argument("--model_type", type=str, 
                        default="mistral_7b",  # 使用 Mistral-7B（推荐，完全兼容 Unsloth）
                        choices=SUPPORTED_MODELS.keys(), 
                        help="选择要微调的模型类型")
    parser.add_argument("--dataset_path", type=str, default="RJUA-QA-V1", 
                        help="RJUA-QA数据集路径或名称")
    parser.add_argument("--output_dir", type=str, default="outputs/mistral-7b-rjua-qa",
                        help="微调模型的输出目录")
    parser.add_argument("--lora_rank", type=int, default=8, 
                        help="LoRA适配器的秩")
    parser.add_argument("--learning_rate", type=float, default=2e-4, 
                        help="学习率")
    parser.add_argument("--per_device_train_batch_size", type=int, default=4,
                        help="每个设备的训练批次大小")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4,
                        help="梯度累积步数")
    parser.add_argument("--max_steps", type=int, default=1000, 
                        help="最大训练步数")
    parser.add_argument("--max_seq_length", type=int, default=1024, 
                        help="最大序列长度")
    parser.add_argument("--eval_steps", type=int, default=50, 
                        help="评估频率")
    parser.add_argument("--save_steps", type=int, default=100, 
                        help="保存模型频率")
    parser.add_argument("--load_in_4bit", action="store_true", default=True,
                        help="是否使用4位量化加载模型")
    parser.add_argument("--do_train", action="store_true", default=True,
                        help="是否进行训练")
    parser.add_argument("--do_eval", action="store_true", default=True,
                        help="是否进行评估")
    parser.add_argument("--resume_from_checkpoint", type=str, default=None, 
                        help="从检查点恢复训练")
    
    return parser.parse_args()


def load_rjua_qa_dataset(dataset_path, split="train"):
    """加载RJUA-QA医疗数据集"""
    try:
        # 尝试从Hugging Face Hub加载
        dataset = load_dataset(dataset_path, split=split)
    except Exception as e:
        logger.warning(f"无法从Hugging Face Hub加载数据集: {e}，尝试从本地加载")
        # 从本地加载
        if not os.path.exists(dataset_path):
            raise ValueError(f"数据集路径不存在: {dataset_path}")
        
        # 假设RJUA-QA数据集是JSONL格式
        data_files = {
            "train": os.path.join(dataset_path, "train.jsonl"),
            "validation": os.path.join(dataset_path, "validation.jsonl"),
            "test": os.path.join(dataset_path, "test.jsonl")
        }
        
        if not os.path.exists(data_files[split]):
            raise ValueError(f"找不到{split}分割的数据文件: {data_files[split]}")
        
        dataset = load_dataset("json", data_files=data_files, split=split)
    
    logger.info(f"加载{split}数据集成功，样本数: {len(dataset)}")
    return dataset

def preprocess_rjua_qa(examples, tokenizer, max_length=1024):
    """预处理RJUA-QA数据集，转换为模型可接受的格式"""
    prompts = []
    
    for question, answer in zip(examples["question"], examples["answer"]):
        # 构建医疗指令模板
        # Qwen2 Base 模型没有固定的聊天模板，使用这个自定义模板是完全可以的
        prompt = f"""### 医疗问题:
{question}

### 专业回答:
{answer}"""
        prompts.append(prompt)
    
    # <--- MODIFIED: Unsloth SFTTrainer 推荐我们只提供 'text' 字段
    # 它会在内部自动处理 tokenization 和 labels
    return {"text": prompts}


def create_model_and_tokenizer(model_type, load_in_4bit=False, max_seq_length=1024): # <--- MODIFIED: 传入 max_seq_length
    """创建模型和分词器 (使用 Unsloth)"""
    model_config = SUPPORTED_MODELS[model_type]
    
    # <--- MODIFIED: 使用 FastLanguageModel.from_pretrained 加载
    # 注：对于 4-bit 量化且处于 DDP（accelerate）环境时，
    # 我们需要把模型加载到当前进程对应的 GPU 上，使用 device_map={'': 'cuda:LOCAL_RANK'}。
    # 否则 accelerate 在 prepare() 时会报错："You can't train a model that has been loaded in 4-bit... on a different device"
    local_rank = int(os.environ.get("LOCAL_RANK", -1))
    if load_in_4bit and local_rank >= 0:
        device_map = {"": f"cuda:{local_rank}"}
    else:
        # 对非量化或非分布式模式使用 None，让后续逻辑管理设备
        device_map = None

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name = model_config["name"],
        max_seq_length = max_seq_length,
        dtype = None, # None 会自动选择 (bf16 or fp16)
        load_in_4bit = load_in_4bit,
        device_map = device_map,
        **model_config["model_kwargs"]
    )
    
    # 确保分词器有pad_token (Qwen2 默认有 <|endoftext|>)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        
    # <--- MODIFIED: FastLanguageModel 内部已处理 prepare_model_for_kbit_training
    
    logger.info(f"成功加载 {model_type} 模型和分词器 (使用 Unsloth)")
    return model, tokenizer

def setup_lora_config(rank=8, model_type="llama2_7b"):
    """设置LoRA配置"""
    
    # Mistral 和 Llama2 使用相同的注意力层结构
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"]
        
    return LoraConfig(
        r=rank,
        lora_alpha=rank * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules
    )

def train_model(model, tokenizer, train_dataset, eval_dataset, args):
    """训练模型（支持单卡和多卡DDP训练）"""
    import os
    
    # 检测分布式训练环境（由 accelerate/torchrun 设置）
    local_rank = int(os.environ.get("LOCAL_RANK", -1))
    is_distributed = local_rank >= 0
    
    # 禁用 accelerate 对量化模型的自动设备准备（与 4-bit/8-bit 量化不兼容）
    # 这很重要，因为我们已经在上面手动设置了设备
    os.environ["ACCELERATE_SKIP_MODEL_PREPARE"] = "true"
    
    # 设置LoRA配置
    lora_config = setup_lora_config(args.lora_rank, args.model_type)

    # 注意：对于 4-bit/8-bit 量化模型，不能使用 .to(device)
    # bitsandbytes 的量化模型已经被正确放置在设备上
    # 只在非量化模型时才需要显式设备移动
    if is_distributed:
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    
    # 仅对非量化模型进行设备移动
    if not args.load_in_4bit and next(model.parameters()).device != device:
        model = model.to(device)
        logger.info(f"Moved model to {device}")
    
    # 如果模型是纯量化加载（4-bit），transformers/Unsloth 不允许直接在量化模型上微调
    # 必须先调用 prepare_model_for_kbit_training，然后显式 attach LoRA 适配器。
    if args.load_in_4bit:
        try:
            model = prepare_model_for_kbit_training(model)
        except Exception as e:
            # 如果 prepare_model_for_kbit_training 不可用或失败，则继续尝试 attach LoRA 直接
            logger.warning(f"prepare_model_for_kbit_training 失败: {e}，继续尝试 attach LoRA")
        # 显式为量化模型附加 LoRA
        model = get_peft_model(model, lora_config)
    else:
        # 对非量化模型，同样附加 LoRA（保证训练时 adapter 已存在）
        model = get_peft_model(model, lora_config)
    
    # 确保 LoRA 适配器参数与 base model 在同一设备
    # 这对多卡 DDP 尤为重要，防止张量设备混合
    try:
        for name, param in model.named_parameters():
            if param.device != device:
                param.data = param.data.to(device)
                if param.grad is not None:
                    param.grad = param.grad.to(device)
        logger.info(f"All model parameters ensured to be on {device}")
    except Exception as e:
        logger.warning(f"Failed to sync parameters to device {device}: {e}")
    
    # 打印可训练参数 (Unsloth 会自动打印)
    # model.print_trainable_parameters()
    
    # 设置训练参数
    training_args = TrainingArguments(
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        warmup_steps=50,
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
        fp16=not is_bfloat16_supported(),
        bf16=is_bfloat16_supported(),
        logging_steps=10,
        eval_steps=args.eval_steps if eval_dataset is not None else None,
        save_steps=args.save_steps,
        # NOTE: 不显式指定 `optim`，以避免与 transformers/Unsloth 中不同实现的不兼容。
        # 若要使用 8-bit 优化器，请改为使用 transformers 支持的名称（例如 'adamw_bnb_8bit')）或由 Unsloth/Trainer 管理。
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        seed=42,
        output_dir=args.output_dir,
        report_to="none",
        # 设置 eval_strategy 与 save_strategy 保持一致，否则 load_best_model_at_end 会报错
        eval_strategy="steps" if eval_dataset is not None else "no",
        save_strategy="steps",
        load_best_model_at_end=True if eval_dataset is not None else False,
        # DDP 模式下，不使用 accelerate 的自动模型准备（与 4-bit 量化不兼容）
        ddp_find_unused_parameters=False,
    )
    
    # 创建训练器
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        dataset_text_field="text", # <--- MODIFIED: 告诉 SFTTrainer 使用 'text' 字段
        max_seq_length=args.max_seq_length,
        # <--- MODIFIED: DataCollatorForSeq2Seq 不需要了，SFTTrainer 会自动处理
        # data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True),
        args=training_args,
        peft_config=None,
    )
    
    # 开始训练
    logger.info("开始训练模型...")
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    
    # 保存模型
    logger.info(f"训练完成，保存模型到 {args.output_dir}")
    # <--- MODIFIED: Unsloth 的保存方式
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    
    return model

def evaluate_model(model, tokenizer, eval_dataset, args):
    """评估模型性能"""
    logger.info("开始评估模型...")
    
    # 加载评估指标
    rouge = Rouge()
    bleu_smoothing = SmoothingFunction().method4
    
    # 准备评估结果列表
    results = []
    
    # 为每个样本生成回答并评估
    for example in eval_dataset:
        question = example["question"]
        reference_answer = example["answer"]
        
        # 构建输入提示
        prompt = f"""### 医疗问题:
{question}

### 专业回答:"""
        
        # <--- MODIFIED: Unsloth / FastLanguageModel 的推理方式
        inputs = tokenizer([prompt], return_tensors="pt", padding=False).to(model.device)
        
        # 生成回答
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=512, # <--- MODIFIED: 限制新生成的 token 数量
                temperature=0.1,
                top_p=0.9,
                top_k=40,
                num_return_sequences=1,
                pad_token_id=tokenizer.eos_token_id # <--- MODIFIED: 设置 pad_token_id
            )
        
        # 解码生成的回答 (只解码新生成的部分)
        generated_output = tokenizer.batch_decode(outputs[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]
        generated_answer = generated_output.strip()
        
        # 计算评估指标
        try:
            # ROUGE分数
            rouge_scores = rouge.get_scores(generated_answer, reference_answer)[0]
            
            # BLEU分数 (处理中文需要分词)
            # 简单的中文字符分词
            gen_tokens = [char for char in generated_answer]
            ref_tokens = [char for char in reference_answer]
            
            bleu_score = sentence_bleu(
                [ref_tokens], 
                gen_tokens,
                smoothing_function=bleu_smoothing
            )
            
            # 保存结果
            results.append({
                "question": question,
                "reference_answer": reference_answer,
                "generated_answer": generated_answer,
                "rouge-1": rouge_scores["rouge-1"]["f"],
                "rouge-2": rouge_scores["rouge-2"]["f"],
                "rouge-l": rouge_scores["rouge-l"]["f"],
                "bleu": bleu_score
            })
        except Exception as e:
            logger.error(f"评估样本时出错: {e}")
            results.append({
                "question": question,
                "reference_answer": reference_answer,
                "generated_answer": generated_answer,
                "rouge-1": 0,
                "rouge-2": 0,
                "rouge-l": 0,
                "bleu": 0
            })
    
    # 计算平均分数
    avg_rouge_1 = np.mean([r["rouge-1"] for r in results])
    avg_rouge_2 = np.mean([r["rouge-2"] for r in results])
    avg_rouge_l = np.mean([r["rouge-l"] for r in results])
    avg_bleu = np.mean([r["bleu"] for r in results])
    
    # 打印评估结果
    logger.info(f"评估结果:")
    logger.info(f"  ROUGE-1: {avg_rouge_1:.4f}")
    logger.info(f"  ROUGE-2: {avg_rouge_2:.4f}")
    logger.info(f"  ROUGE-L: {avg_rouge_l:.4f}")
    logger.info(f"  BLEU: {avg_bleu:.4f}")
    
    # 保存详细结果
    results_file = os.path.join(args.output_dir, "evaluation_results.json")
    with open(results_file, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    logger.info(f"详细评估结果已保存到 {results_file}")
    
    return {
        "rouge-1": avg_rouge_1,
        "rouge-2": avg_rouge_2,
        "rouge-l": avg_rouge_l,
        "bleu": avg_bleu
    }

def main():
    args = parse_args()

    # 检查输出目录
    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)
    
    # 记录参数
    params_file = os.path.join(args.output_dir, "training_params.json")
    with open(params_file, "w") as f:
        json.dump(vars(args), f, indent=2)
    
    # <--- MODIFIED: 使用 Unsloth 创建模型和分词器
    model, tokenizer = create_model_and_tokenizer(
        args.model_type, 
        args.load_in_4bit,
        args.max_seq_length
    )
    
    # 加载数据集
    if args.do_train:
        train_dataset = load_rjua_qa_dataset(args.dataset_path, split="train")
        eval_dataset = load_rjua_qa_dataset(args.dataset_path, split="validation")
        
        # 预处理数据集
        # <--- MODIFIED: 更新预处理，只保留 "text" 字段
        train_dataset = train_dataset.map(
            lambda x: preprocess_rjua_qa(x, tokenizer, args.max_seq_length),
            batched=True,
            remove_columns=train_dataset.column_names
        )
        
        eval_dataset = eval_dataset.map(
            lambda x: preprocess_rjua_qa(x, tokenizer, args.max_seq_length),
            batched=True,
            remove_columns=eval_dataset.column_names
        )
        
        # 训练模型
        model = train_model(model, tokenizer, train_dataset, eval_dataset, args)
    
    # 评估模型
    if args.do_eval:
        # 如果没有训练，加载微调后的模型
        if not args.do_train:
            logger.info(f"未进行训练，从 {args.output_dir} 加载适配器...")
            # <--- MODIFIED: Unsloth 加载适配器的方式
            model = FastLanguageModel.from_pretrained(
                model_name = args.output_dir,
                max_seq_length = args.max_seq_length,
                dtype = None,
                load_in_4bit = args.load_in_4bit,
                device_map = "auto",
            )
        
        eval_dataset = load_rjua_qa_dataset(args.dataset_path, split="test")
        
        # 评估模型
        evaluate_model(model, tokenizer, eval_dataset, args)

if __name__ == "__main__":
    main()