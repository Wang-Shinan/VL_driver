#!/usr/bin/env python3
"""
Qwen2.5-VL 微调训练脚本 (使用 transformers + peft 原生方式)
适用于对训练流程需要更细粒度控制的场景

支持:
- Qwen2.5-VL-7B / 3B
- LoRA / QLoRA 微调
- 多 GPU (通过 accelerate)
- DeepSpeed ZeRO-2/3
"""

import os
import json
import argparse
import torch
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional, List

from transformers import (
    AutoProcessor,
    Qwen2_5_VLForConditionalGeneration,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq,
)
from peft import LoraConfig, get_peft_model, TaskType
from qwen_vl_utils import process_vision_info


# ==================== 数据集 ====================

class SuScapeQ6Dataset(torch.utils.data.Dataset):
    """SuScape Q6 数据集 - 行为决策预测"""
    
    def __init__(self, data_path: str, processor, max_length: int = 2048,
                 max_pixels: int = 1003520, is_training: bool = True):
        with open(data_path, "r", encoding="utf-8") as f:
            self.data = json.load(f)
        self.processor = processor
        self.max_length = max_length
        self.max_pixels = max_pixels
        self.is_training = is_training
        self.min_pixels = max_pixels // 4
        
        print(f"[Dataset] 加载 {len(self.data)} 条样本 from {data_path}")
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        convs = item["conversations"]
        
        # 构建 messages
        messages = [
            {
                "role": "user",
                "content": self._process_content(convs[0]["value"], item["image"]),
            },
            {
                "role": "assistant",
                "content": convs[1]["value"],
            }
        ]
        
        # 应用 chat template
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )
        
        # 处理图像
        image_inputs, video_inputs = process_vision_info(messages)
        
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
            max_length=self.max_length,
            truncation=True,
        )
        
        # 移除 batch 维度
        inputs = {k: v.squeeze(0) for k, v in inputs.items()}
        
        # 标签 = input_ids 的 shift 版本（causal LM）
        labels = inputs["input_ids"].clone()
        # mask掉 padding 和 special tokens
        if self.processor.tokenizer.pad_token_id is not None:
            labels[labels == self.processor.tokenizer.pad_token_id] = -100
        
        # 只对 assistant 的回复计算 loss
        # 简化处理：mask 掉 user 部分的 token
        inputs["labels"] = labels
        
        return inputs
    
    def _process_content(self, content: str, image_path: str) -> list:
        """将 sharegpt 格式的 content 转换为 Qwen2.5-VL 的多模态格式"""
        parts = []
        
        # 替换 <image> 标记为 Qwen 格式
        segments = content.split("<image>")
        
        for i, segment in enumerate(segments):
            if i > 0:
                # 在每个 <image> 位置插入图像
                parts.append({
                    "type": "image",
                    "image": image_path if i == 1 else image_path,  # 简化处理
                    "resized_height": None,
                    "resized_width": None,
                })
            if segment.strip():
                parts.append({
                    "type": "text",
                    "text": segment.strip(),
                })
        
        # 如果没有 <image> 标记但有多模态内容
        if not any(p.get("type") == "image" for p in parts) and image_path:
            parts.insert(0, {
                "type": "image",
                "image": image_path,
            })
        
        return parts


# ==================== 数据 Collator ====================

class MultiModalDataCollator:
    """多模态数据 collator，处理变长序列"""
    
    def __init__(self, processor, max_length: int = 2048):
        self.processor = processor
        self.max_length = max_length
    
    def __call__(self, features):
        batch = {}
        
        # 收集所有 key
        keys = features[0].keys()
        
        for key in keys:
            if key == "labels":
                # Pad labels with -100
                sequences = [f[key] for f in features]
                max_len = max(s.shape[0] for s in sequences)
                padded = []
                for s in sequences:
                    if s.shape[0] < max_len:
                        pad = torch.full((max_len - s.shape[0],), -100, dtype=s.dtype)
                        padded.append(torch.cat([s, pad]))
                    else:
                        padded.append(s)
                batch[key] = torch.stack(padded)
            else:
                try:
                    batch[key] = torch.stack([f[key] for f in features])
                except:
                    batch[key] = [f[key] for f in features]
        
        return batch


# ==================== LoRA 配置 ====================

def get_lora_config(rank: int = 64, alpha: int = 128, 
                    target_modules: str = "all", dropout: float = 0.05) -> LoraConfig:
    """创建 LoRA 配置"""
    if target_modules == "all":
        targets = [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ]
    elif target_modules == "attention":
        targets = ["q_proj", "k_proj", "v_proj", "o_proj"]
    else:
        targets = target_modules.split(",")
    
    config = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        target_modules=targets,
        lora_dropout=dropout,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    
    print(f"[LoRA] rank={rank}, alpha={alpha}, targets={targets}")
    return config


# ==================== 主训练流程 ====================

def train(args):
    # 1. 加载 processor 和 model
    print(f"[INFO] 加载模型: {args.model_name}")
    
    processor = AutoProcessor.from_pretrained(
        args.model_name,
        min_pixels=args.min_pixels,
        max_pixels=args.max_pixels,
    )
    
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="eager",  # RTX 5090 跳过 flash-attn，用 eager attention
    )
    
    # 2. 应用 LoRA
    lora_config = get_lora_config(
        rank=args.lora_rank,
        alpha=args.lora_alpha,
        target_modules=args.lora_target,
        dropout=args.lora_dropout,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    
    # 3. 加载数据
    train_dataset = SuScapeQ6Dataset(
        args.train_data, processor, 
        max_length=args.max_length,
        max_pixels=args.max_pixels,
        is_training=True,
    )
    
    val_dataset = None
    if args.val_data and os.path.exists(args.val_data):
        val_dataset = SuScapeQ6Dataset(
            args.val_data, processor,
            max_length=args.max_length,
            max_pixels=args.max_pixels,
            is_training=False,
        )
    
    # 4. 训练参数
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.num_epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate,
        warmup_ratio=args.warmup_ratio,
        bf16=True,
        logging_steps=10,
        save_strategy="epoch",
        eval_strategy="epoch" if val_dataset else "no",
        save_total_limit=3,
        gradient_checkpointing=args.gradient_checkpointing,
        report_to="tensorboard",
        remove_unused_columns=False,
        dataloader_pin_memory=False,
    )
    
    # 5. 数据 collator
    data_collator = MultiModalDataCollator(processor, max_length=args.max_length)
    
    # 6. Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
    )
    
    # 7. 开始训练
    print("\n" + "="*50)
    print("  开始训练!")
    print("="*50 + "\n")
    
    trainer.train()
    
    # 8. 保存模型
    trainer.save_model(os.path.join(args.output_dir, "final"))
    processor.save_pretrained(os.path.join(args.output_dir, "final"))
    
    print(f"\n[DONE] 训练完成！模型保存在: {args.output_dir}/final")


# ==================== 命令行入口 ====================

def main():
    parser = argparse.ArgumentParser(description="Qwen2.5-VL LoRA 微调")
    
    # 模型
    parser.add_argument("--model-name", type=str, 
                        default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--flash-attn", action="store_true", default=False, help="已废弃，RTX 5090 强制 eager")
    
    # 数据
    parser.add_argument("--train-data", type=str, required=True)
    parser.add_argument("--val-data", type=str, default=None)
    
    # LoRA
    parser.add_argument("--lora-rank", type=int, default=64)
    parser.add_argument("--lora-alpha", type=int, default=128)
    parser.add_argument("--lora-target", type=str, default="all")
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    
    # 训练
    parser.add_argument("--num-epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--max-pixels", type=int, default=1003520)
    parser.add_argument("--min-pixels", type=int, default=250880)
    
    # 输出
    parser.add_argument("--output-dir", type=str, 
                        default="./output/qwen25vl-7b-q6-lora")
    parser.add_argument("--gradient-checkpointing", action="store_true", default=True)
    
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
