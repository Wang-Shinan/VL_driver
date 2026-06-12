#!/usr/bin/env python3
"""
推理脚本 - 使用微调后的 Qwen2.5-VL 模型进行行为决策预测
支持:
- 单张/批量推理
- 原始模型 vs 微调模型对比
- 多种输入格式（单图/多视角）
"""

import os
import json
import argparse
import torch
from pathlib import Path
from PIL import Image
from typing import Optional

from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from peft import PeftModel
from qwen_vl_utils import process_vision_info


def load_model(model_name: str, lora_path: Optional[str] = None, 
               device: str = "cuda", max_pixels: int = 1003520):
    """加载模型（可选加载 LoRA 权重）"""
    print(f"[INFO] 加载基础模型: {model_name}")
    
    processor = AutoProcessor.from_pretrained(
        model_name,
        min_pixels=max_pixels // 4,
        max_pixels=max_pixels,
    )
    
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="eager",
    )
    
    if lora_path:
        print(f"[INFO] 加载 LoRA 权重: {lora_path}")
        model = PeftModel.from_pretrained(model, lora_path)
        model = model.merge_and_unload()  # 合并 LoRA 权重以加速推理
    
    model.eval()
    print(f"[INFO] 模型加载完成，参数量: {sum(p.numel() for p in model.parameters()) / 1e9:.1f}B")
    return model, processor


def build_multiview_messages(image_paths: dict, prompt_text: str, 
                            speed: Optional[float] = None,
                            navi_command: Optional[str] = None) -> list:
    """
    构建多视角输入消息
    
    Args:
        image_paths: {"front": path, "front_left": path, ...}
        prompt_text: 问题文本
        speed: 当前车速
        navi_command: 导航指令
    """
    content = []
    
    # 添加各视角图像
    view_order = ["front", "front_right", "front_left", "rear", "rear_left", "rear_right"]
    view_labels = {
        "front": "FRONT VIEW",
        "front_right": "FRONT RIGHT VIEW",
        "front_left": "FRONT LEFT VIEW",
        "rear": "BACK VIEW",
        "rear_left": "BACK LEFT VIEW",
        "rear_right": "BACK RIGHT VIEW",
    }
    
    for view in view_order:
        if view in image_paths and os.path.exists(image_paths[view]):
            content.append({"type": "text", "text": f"<{view_labels[view]}>:"})
            content.append({
                "type": "image",
                "image": f"file://{image_paths[view]}",
            })
    
    # 添加速度和导航信息
    context = ""
    if speed is not None:
        context += f"Your current speed is {speed} m/s"
    if navi_command is not None:
        if context:
            context += f", the navigation command is '{navi_command}'"
        else:
            context += f"The navigation command is '{navi_command}'"
    
    if context:
        content.append({"type": "text", "text": context + ". "})
    
    # 添加问题
    content.append({"type": "text", "text": prompt_text})
    
    messages = [{"role": "user", "content": content}]
    return messages


def build_single_view_messages(image_path: str, prompt_text: str) -> list:
    """构建单视角输入消息"""
    content = [
        {"type": "image", "image": f"file://{image_path}"},
        {"type": "text", "text": prompt_text},
    ]
    return [{"role": "user", "content": content}]


def infer_single(model, processor, messages: list, 
                 max_new_tokens: int = 256, temperature: float = 0.1) -> str:
    """单条推理"""
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    ).to(model.device)
    
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=temperature > 0,
            top_p=0.9 if temperature > 0 else 1.0,
        )
    
    # 只解码新生成的 token
    generated_ids = output_ids[:, inputs["input_ids"].shape[1]:]
    response = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
    return response.strip()


def infer_dataset(model, processor, data_path: str, output_path: str,
                  max_samples: Optional[int] = None, temperature: float = 0.1):
    """对整个数据集进行推理"""
    with open(data_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    if max_samples:
        data = data[:max_samples]
    
    results = []
    for i, item in enumerate(data):
        convs = item["conversations"]
        image_path = item.get("image", "")
        
        # 构建消息（只取 user 部分）
        messages = [{"role": "user", "content": []}]
        
        # 处理用户消息中的 <image> 标记
        user_text = convs[0]["value"]
        segments = user_text.split("<image>")
        
        for j, segment in enumerate(segments):
            if j > 0 and image_path:
                messages[0]["content"].append({
                    "type": "image",
                    "image": f"file://{os.path.abspath(image_path)}",
                })
            if segment.strip():
                messages[0]["content"].append({
                    "type": "text",
                    "text": segment.strip(),
                })
        
        # 推理
        prediction = infer_single(model, processor, messages, temperature=temperature)
        ground_truth = convs[1]["value"]
        
        results.append({
            "id": item.get("id", f"sample_{i}"),
            "prediction": prediction,
            "ground_truth": ground_truth,
            "image": image_path,
        })
        
        if (i + 1) % 10 == 0:
            print(f"[Progress] {i+1}/{len(data)}")
    
    # 保存结果
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    print(f"[DONE] 推理完成: {len(results)} 条结果 -> {output_path}")
    return results


# ==================== 主入口 ====================

def main():
    parser = argparse.ArgumentParser(description="Qwen2.5-VL 推理")
    parser.add_argument("--model-name", type=str, default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--lora-path", type=str, default=None, help="LoRA 权重路径")
    parser.add_argument("--mode", type=str, choices=["single", "dataset"], default="dataset")
    
    # 单图模式参数
    parser.add_argument("--image", type=str, help="单张图片路径")
    parser.add_argument("--prompt", type=str, default="What is the driving behavior in this image?")
    
    # 数据集模式参数
    parser.add_argument("--data-path", type=str, help="测试集 JSON 路径")
    parser.add_argument("--output-path", type=str, default="./output/predictions.json")
    parser.add_argument("--max-samples", type=int, default=None)
    
    # 推理参数
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--max-pixels", type=int, default=1003520)
    
    args = parser.parse_args()
    
    # 加载模型
    model, processor = load_model(
        args.model_name, args.lora_path, max_pixels=args.max_pixels
    )
    
    if args.mode == "single":
        # 单图推理
        messages = build_single_view_messages(args.image, args.prompt)
        response = infer_single(model, processor, messages, 
                               max_new_tokens=args.max_new_tokens,
                               temperature=args.temperature)
        print(f"\n{'='*50}")
        print(f"Question: {args.prompt}")
        print(f"Answer: {response}")
        print(f"{'='*50}")
    
    elif args.mode == "dataset":
        # 数据集批量推理
        infer_dataset(
            model, processor, args.data_path, args.output_path,
            max_samples=args.max_samples, temperature=args.temperature
        )


if __name__ == "__main__":
    main()
