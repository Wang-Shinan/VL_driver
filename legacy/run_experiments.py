#!/usr/bin/env python3
"""
对比实验运行器 - 自动运行多组实验并汇总结果
用于项目报告中的模型/设置对比分析
"""

import os
import json
import subprocess
import argparse
from pathlib import Path
from datetime import datetime


# ==================== 实验配置 ====================

# 每组实验定义: (实验名, 训练参数覆盖, 描述)
EXPERIMENTS = {
    # Exp1: 模型大小对比
    "exp1_model_size": {
        "description": "模型大小对比: 3B vs 7B",
        "experiments": [
            {
                "name": "3b_lora64",
                "model": "Qwen/Qwen2.5-VL-3B-Instruct",
                "lora_rank": 64,
                "lora_alpha": 128,
            },
            {
                "name": "7b_lora64",
                "model": "Qwen/Qwen2.5-VL-7B-Instruct",
                "lora_rank": 64,
                "lora_alpha": 128,
            },
        ]
    },
    
    # Exp2: LoRA 秩对比
    "exp2_lora_rank": {
        "description": "LoRA 秩对比: rank=16 vs 32 vs 64",
        "experiments": [
            {"name": "rank16", "model": "Qwen/Qwen2.5-VL-7B-Instruct", "lora_rank": 16, "lora_alpha": 32},
            {"name": "rank32", "model": "Qwen/Qwen2.5-VL-7B-Instruct", "lora_rank": 32, "lora_alpha": 64},
            {"name": "rank64", "model": "Qwen/Qwen2.5-VL-7B-Instruct", "lora_rank": 64, "lora_alpha": 128},
        ]
    },
    
    # Exp3: 微调 vs 不微调
    "exp3_finetune_vs_zeroshot": {
        "description": "微调 vs 不微调",
        "experiments": [
            {"name": "zeroshot", "model": "Qwen/Qwen2.5-VL-7B-Instruct", "skip_train": True},
            {"name": "lora64", "model": "Qwen/Qwen2.5-VL-7B-Instruct", "lora_rank": 64, "lora_alpha": 128},
        ]
    },
    
    # Exp4: 标签格式对比
    "exp4_label_format": {
        "description": "标签格式对比: 自然语言 vs 结构化标签",
        "experiments": [
            {"name": "natural_lang", "model": "Qwen/Qwen2.5-VL-7B-Instruct", "task": "q6", "lora_rank": 64},
            {"name": "structured", "model": "Qwen/Qwen2.5-VL-7B-Instruct", "task": "q6_simple", "lora_rank": 64},
        ]
    },
}


# ==================== 实验执行 ====================

def run_single_experiment(exp_config: dict, base_args: dict, output_root: str):
    """运行单个实验"""
    name = exp_config["name"]
    model = exp_config.get("model", base_args.get("model", "Qwen/Qwen2.5-VL-7B-Instruct"))
    task = exp_config.get("task", base_args.get("task", "q6"))
    lora_rank = exp_config.get("lora_rank", 64)
    lora_alpha = exp_config.get("lora_alpha", lora_rank * 2)
    skip_train = exp_config.get("skip_train", False)
    
    exp_dir = os.path.join(output_root, name)
    os.makedirs(exp_dir, exist_ok=True)
    
    print(f"\n{'='*60}")
    print(f"  实验: {name}")
    print(f"  模型: {model}")
    print(f"  任务: {task}")
    print(f"  LoRA: rank={lora_rank}, alpha={lora_alpha}")
    print(f"  输出: {exp_dir}")
    print(f"{'='*60}")
    
    # Step 1: 数据预处理（如果还没有）
    data_dir = os.path.join(base_args["data_root"], task)
    train_data = os.path.join(data_dir, f"{task}_train.json")
    test_data = os.path.join(data_dir, f"{task}_test.json")
    
    if not os.path.exists(train_data):
        print("[Step 1] 数据预处理...")
        subprocess.run([
            "python3", "scripts/prepare_data.py",
            "--task", task,
            "--fix-paths",
            "--output-dir", base_args["data_root"],
        ], check=True)
    else:
        print("[Step 1] 数据已存在，跳过预处理")
    
    # Step 2: 训练
    model_dir = os.path.join(exp_dir, "model")
    
    if not skip_train:
        print("\n[Step 2] 训练...")
        train_cmd = [
            "python3", "scripts/train_transformers_peft.py",
            "--model-name", model,
            "--train-data", train_data,
            "--output-dir", model_dir,
            "--lora-rank", str(lora_rank),
            "--lora-alpha", str(lora_alpha),
            "--num-epochs", str(base_args.get("epochs", 3)),
            "--learning-rate", str(base_args.get("lr", 1e-4)),
        ]
        
        val_data = os.path.join(data_dir, f"{task}_val.json")
        if os.path.exists(val_data):
            train_cmd.extend(["--val-data", val_data])
        
        print(f"  命令: {' '.join(train_cmd)}")
        subprocess.run(train_cmd, check=True)
    else:
        print("\n[Step 2] 跳过训练（zero-shot 模式）")
    
    # Step 3: 推理
    print("\n[Step 3] 推理...")
    pred_path = os.path.join(exp_dir, "predictions.json")
    
    infer_cmd = [
        "python3", "scripts/inference.py",
        "--model-name", model,
        "--mode", "dataset",
        "--data-path", test_data,
        "--output-path", pred_path,
        "--temperature", "0.1",
    ]
    
    if not skip_train:
        lora_path = os.path.join(model_dir, "final")
        infer_cmd.extend(["--lora-path", lora_path])
    
    subprocess.run(infer_cmd, check=True)
    
    # Step 4: 评估
    print("\n[Step 4] 评估...")
    eval_dir = os.path.join(exp_dir, "eval")
    
    subprocess.run([
        "python3", "scripts/evaluate.py",
        "--predictions", pred_path,
        "--output-dir", eval_dir,
        "--task", "q6",
    ], check=True)
    
    print(f"\n[DONE] 实验 {name} 完成！结果: {eval_dir}")
    return eval_dir


def run_experiment_group(group_name: str, output_root: str, base_args: dict):
    """运行一组对比实验"""
    if group_name not in EXPERIMENTS:
        print(f"[ERROR] 未知实验组: {group_name}")
        print(f"可选: {list(EXPERIMENTS.keys())}")
        return
    
    group = EXPERIMENTS[group_name]
    group_dir = os.path.join(output_root, group_name)
    
    print(f"\n{'#'*70}")
    print(f"  实验组: {group_name}")
    print(f"  描述: {group['description']}")
    print(f"  子实验数: {len(group['experiments'])}")
    print(f"{'#'*70}")
    
    eval_dirs = []
    labels = []
    
    for exp_config in group["experiments"]:
        eval_dir = run_single_experiment(exp_config, base_args, group_dir)
        eval_dirs.append(eval_dir)
        labels.append(exp_config["name"])
    
    # 汇总对比
    compare_dir = os.path.join(group_dir, "comparison")
    subprocess.run([
        "python3", "scripts/evaluate.py",
        "--compare",
        "--compare-dirs", *eval_dirs,
        "--compare-labels", *labels,
        "--output-dir", compare_dir,
        "--task", "q6",
    ], check=True)
    
    print(f"\n{'#'*70}")
    print(f"  实验组 {group_name} 全部完成！")
    print(f"  对比结果: {compare_dir}")
    print(f"{'#'*70}")


# ==================== 主入口 ====================

def main():
    parser = argparse.ArgumentParser(description="对比实验运行器")
    parser.add_argument("--experiment", type=str, required=True,
                        choices=list(EXPERIMENTS.keys()),
                        help="要运行的实验组")
    parser.add_argument("--output-root", type=str, 
                        default="./output/experiments",
                        help="实验输出根目录")
    parser.add_argument("--data-root", type=str, 
                        default="./data",
                        help="数据根目录")
    parser.add_argument("--model", type=str,
                        default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--task", type=str, default="q6")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-4)
    
    args = parser.parse_args()
    
    base_args = {
        "data_root": args.data_root,
        "model": args.model,
        "task": args.task,
        "epochs": args.epochs,
        "lr": args.lr,
    }
    
    run_experiment_group(args.experiment, args.output_root, base_args)


if __name__ == "__main__":
    main()
