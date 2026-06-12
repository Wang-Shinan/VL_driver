#!/usr/bin/env python3
"""
数据预处理脚本 - 将 suscape QA sharegpt 格式转换为微调所需的格式
支持多种任务类型和训练框架输出

主要功能:
1. 数据清洗与去重
2. 训练/验证/测试集划分
3. 类别均衡采样（可选）
4. 输出为 ms-swift / LLaMA-Factory 兼容格式
"""

import json
import os
import random
import argparse
from collections import Counter
from pathlib import Path
from typing import Optional


# ==================== 任务定义 ====================

TASK_Q6 = "q6"        # 速度+路径决策预测（核心任务）
TASK_Q3 = "q3"        # 决策解释
TASK_Q4 = "q4"        # 交通灯识别
TASK_Q6_SIMPLE = "q6_simple"  # q6 简化版：只输出结构化标签

ALL_TASKS = [TASK_Q6, TASK_Q3, TASK_Q4, TASK_Q6_SIMPLE]


# ==================== 数据路径 ====================

DEFAULT_SHAREGPT_DIR = os.path.expanduser("~/Desktop/suscape_qa_sharegpt")
DEFAULT_SCENES_DIR = os.path.expanduser("~/Desktop/suscape_scenes")
DEFAULT_OUTPUT_DIR = os.path.expanduser("~/Desktop/autodrive-multimodal/data")


# ==================== 数据加载 ====================

def load_qa_data(sharegpt_dir: str, qa_name: str) -> list:
    """加载指定 QA 类型的数据"""
    filepath = os.path.join(sharegpt_dir, f"suscape_NQA_{qa_name}.json")
    if not os.path.exists(filepath):
        print(f"[WARN] 文件不存在: {filepath}")
        return []
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)
    print(f"[INFO] 加载 {qa_name}: {len(data)} 条样本")
    return data


def extract_q6_label(answer: str) -> str:
    """从 q6 回答中提取 SPEED+PATH 标签"""
    if "<SPEED PATH PLAN>" in answer:
        content = answer.split("<SPEED PATH PLAN>")[1]
        content = content.split("</SPEED PATH PLAN>")[0]
        return content.strip().lower()
    return answer.strip().lower()


def normalize_q6_label(label: str) -> str:
    """将自然语言的 q6 标签规范化为标准格式"""
    label = label.strip().lower()
    
    # 速度映射
    speed_map = {
        "maintain the current speed": "KEEP",
        "keep": "KEEP",
        "accelerate": "ACCELERATE", 
        "decelerate": "DECELERATE",
        "stop the car": "STOP",
        "stop": "STOP",
    }
    # 路径映射
    path_map = {
        "go straight": "STRAIGHT",
        "straight": "STRAIGHT",
        "turn right": "RIGHT_TURN",
        "turn left": "LEFT_TURN",
        "change to the right lane": "RIGHT_CHANGE",
        "change to the left lane": "LEFT_CHANGE",
        "right change": "RIGHT_CHANGE",
        "left change": "LEFT_CHANGE",
        "right turn": "RIGHT_TURN",
        "left turn": "LEFT_TURN",
    }
    
    speed = "KEEP"
    path = "STRAIGHT"
    
    for key, val in speed_map.items():
        if key in label:
            speed = val
            break
    
    for key, val in path_map.items():
        if key in label:
            path = val
            break
    
    return f"{speed}, {path}"


# ==================== 数据清洗 ====================

def clean_q6_data(data: list, simplify: bool = False) -> list:
    """清洗 q6 数据，规范化标签"""
    cleaned = []
    for item in data:
        convs = item["conversations"]
        if len(convs) != 2:
            continue
        
        user_msg = convs[0]["value"]
        assistant_msg = convs[1]["value"]
        image = item.get("image", "")
        
        # 检查图片路径
        if not image:
            continue
        
        # 提取并规范化标签
        raw_label = extract_q6_label(assistant_msg)
        normalized = normalize_q6_label(raw_label)
        
        if simplify:
            # 简化版：直接输出结构化标签
            new_assistant_msg = f"<SPEED PATH PLAN>{normalized}</SPEED PATH PLAN>"
        else:
            # 保持原始回答格式
            new_assistant_msg = assistant_msg
        
        cleaned.append({
            "id": item.get("id", ""),
            "conversations": [
                {"from": "human", "value": user_msg},
                {"from": "gpt", "value": new_assistant_msg}
            ],
            "image": image,
            "_label": normalized,  # 用于统计
        })
    
    return cleaned


def clean_q3_data(data: list) -> list:
    """清洗 q3 数据（决策解释）"""
    cleaned = []
    for item in data:
        convs = item["conversations"]
        if len(convs) != 2:
            continue
        
        # q3 有多张图片（6视角），检查 image 字段
        image = item.get("image", "")
        if not image:
            continue
        
        cleaned.append({
            "id": item.get("id", ""),
            "conversations": [
                {"from": "human", "value": convs[0]["value"]},
                {"from": "gpt", "value": convs[1]["value"]}
            ],
            "image": image,
        })
    
    return cleaned


def clean_q4_data(data: list) -> list:
    """清洗 q4 数据（交通灯识别）"""
    cleaned = []
    for item in data:
        convs = item["conversations"]
        if len(convs) != 2:
            continue
        
        image = item.get("image", "")
        if not image:
            continue
        
        cleaned.append({
            "id": item.get("id", ""),
            "conversations": [
                {"from": "human", "value": convs[0]["value"]},
                {"from": "gpt", "value": convs[1]["value"]}
            ],
            "image": image,
            "_label": convs[1]["value"].strip(),  # Red/Green/Yellow/None
        })
    
    return cleaned


# ==================== 数据划分 ====================

def split_data(data: list, train_ratio: float = 0.8, val_ratio: float = 0.1, 
               seed: int = 42) -> tuple:
    """划分训练/验证/测试集，保持类别比例（stratified split）"""
    random.seed(seed)
    
    # 按标签分组（如果有 _label 字段）
    has_label = any("_label" in item for item in data)
    
    if has_label:
        label_groups = {}
        for item in data:
            label = item.get("_label", "unknown")
            if label not in label_groups:
                label_groups[label] = []
            label_groups[label].append(item)
        
        train, val, test = [], [], []
        for label, items in label_groups.items():
            random.shuffle(items)
            n = len(items)
            n_train = max(1, int(n * train_ratio))
            n_val = max(1, int(n * val_ratio))
            
            train.extend(items[:n_train])
            val.extend(items[n_train:n_train + n_val])
            test.extend(items[n_train + n_val:])
        
        random.shuffle(train)
        random.shuffle(val)
        random.shuffle(test)
    else:
        shuffled = data.copy()
        random.shuffle(shuffled)
        n = len(shuffled)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)
        
        train = shuffled[:n_train]
        val = shuffled[n_train:n_train + n_val]
        test = shuffled[n_train + n_val:]
    
    return train, val, test


# ==================== 类别均衡 ====================

def balance_data(data: list, strategy: str = "upsample", seed: int = 42) -> list:
    """
    类别均衡采样
    strategy: upsample (过采样少数类) / downsample (欠采样多数类) / none
    """
    if strategy == "none":
        return data
    
    label_groups = {}
    for item in data:
        label = item.get("_label", "unknown")
        if label not in label_groups:
            label_groups[label] = []
        label_groups[label].append(item)
    
    if strategy == "upsample":
        max_count = max(len(items) for items in label_groups.values())
        random.seed(seed)
        balanced = []
        for label, items in label_groups.items():
            if len(items) < max_count:
                # 过采样
                extra = random.choices(items, k=max_count - len(items))
                balanced.extend(items + extra)
            else:
                balanced.extend(items)
        random.shuffle(balanced)
        return balanced
    
    elif strategy == "downsample":
        min_count = min(len(items) for items in label_groups.values())
        random.seed(seed)
        balanced = []
        for label, items in label_groups.items():
            sampled = random.sample(items, min(min_count, len(items)))
            balanced.extend(sampled)
        random.shuffle(balanced)
        return balanced
    
    return data


# ==================== 输出格式 ====================

def save_sharegpt(data: list, output_path: str):
    """保存为 sharegpt 格式（LLaMA-Factory 兼容）"""
    output = []
    for item in data:
        entry = {
            "id": item.get("id", ""),
            "conversations": item["conversations"],
            "image": item["image"],
        }
        output.append(entry)
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f"[INFO] 保存 {len(output)} 条到 {output_path}")


def save_ms_swift(data: list, output_path: str):
    """保存为 ms-swift 格式（messages 格式）"""
    output = []
    for item in data:
        convs = item["conversations"]
        entry = {
            "messages": [
                {"role": "user", "content": convs[0]["value"]},
                {"role": "assistant", "content": convs[1]["value"]}
            ],
            "images": [item["image"]],
        }
        output.append(entry)
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f"[INFO] 保存 {len(output)} 条到 {output_path}")


def generate_dataset_info(output_dir: str, task_name: str):
    """生成 dataset_info.json 供 LLaMA-Factory 使用"""
    info = {}
    for split in ["train", "val", "test"]:
        key = f"suscape_{task_name}_{split}"
        info[key] = {
            "file_name": f"{task_name}_{split}.json",
            "formatting": "sharegpt",
            "columns": {
                "messages": "conversations",
                "images": "image"
            },
            "tags": {
                "role_tag": "from",
                "content_tag": "value",
                "user_tag": "human",
                "assistant_tag": "gpt"
            }
        }
    
    info_path = os.path.join(output_dir, "dataset_info.json")
    with open(info_path, "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
    print(f"[INFO] 生成 dataset_info.json -> {info_path}")


# ==================== 修复图片路径 ====================

def fix_image_paths(data: list, scenes_dir: str) -> list:
    """将相对路径转换为绝对路径
    
    原始数据中的图片路径格式: ../../suscape_scenes/scene-000000/camera/front/xxx.jpg
    需要替换为: {scenes_dir}/scene-000000/camera/front/xxx.jpg
    """
    scenes_dir = os.path.abspath(scenes_dir)
    fixed_count = 0
    missing_count = 0
    
    for item in data:
        img = item.get("image", "")
        if not img:
            continue
            
        if "../suscape_scenes/" in img:
            # 从相对路径中提取 scene/xxx 部分
            # ../../suscape_scenes/scene-000000/camera/front/xxx.jpg
            # → scene-000000/camera/front/xxx.jpg
            scene_part = img.split("suscape_scenes/")[-1]
            new_path = os.path.join(scenes_dir, scene_part)
            item["image"] = new_path
            fixed_count += 1
            if not os.path.exists(new_path):
                missing_count += 1
        elif img.startswith("../"):
            # 其他相对路径，基于 sharegpt 目录解析
            item["image"] = os.path.normpath(
                os.path.join(DEFAULT_SHAREGPT_DIR, img)
            )
        elif not os.path.isabs(img):
            item["image"] = os.path.join(scenes_dir, img)
    
    print(f"[INFO] 路径修复: {fixed_count} 条, 图片缺失: {missing_count} 条")
    return data


# ==================== 统计输出 ====================

def print_stats(data: list, name: str):
    """打印数据统计信息"""
    print(f"\n{'='*50}")
    print(f"数据集: {name}")
    print(f"总样本数: {len(data)}")
    
    # 标签分布
    labels = [item.get("_label", "N/A") for item in data]
    if any(l != "N/A" for l in labels):
        counter = Counter(labels)
        print(f"\n标签分布:")
        for label, count in counter.most_common():
            pct = count / len(data) * 100
            print(f"  {label:30s}: {count:5d} ({pct:5.1f}%)")
    
    # 图片数量统计
    img_counts = Counter()
    for item in data:
        user_msg = item["conversations"][0]["value"]
        n_images = user_msg.count("<image>")
        img_counts[n_images] += 1
    
    print(f"\n每样本图片数分布:")
    for n_img, count in sorted(img_counts.items()):
        print(f"  {n_img} 张图片: {count} 条样本")


# ==================== 主流程 ====================

def main():
    parser = argparse.ArgumentParser(description="SuScape QA 数据预处理")
    parser.add_argument("--sharegpt-dir", type=str, default=DEFAULT_SHAREGPT_DIR)
    parser.add_argument("--scenes-dir", type=str, default=DEFAULT_SCENES_DIR)
    parser.add_argument("--output-dir", type=str, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--task", type=str, default="q6", choices=ALL_TASKS,
                        help="任务类型")
    parser.add_argument("--balance", type=str, default="none",
                        choices=["none", "upsample", "downsample"],
                        help="类别均衡策略")
    parser.add_argument("--format", type=str, default="sharegpt",
                        choices=["sharegpt", "ms_swift"],
                        help="输出格式")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fix-paths", action="store_true",
                        help="将相对路径转为绝对路径")
    args = parser.parse_args()
    
    print(f"任务: {args.task}")
    print(f"输出格式: {args.format}")
    print(f"类别均衡: {args.balance}")
    
    # 1. 加载数据
    qa_name = args.task.replace("_simple", "")
    raw_data = load_qa_data(args.sharegpt_dir, qa_name)
    
    if not raw_data:
        print("[ERROR] 未加载到数据，退出")
        return
    
    # 2. 清洗数据
    if args.task == TASK_Q6:
        cleaned = clean_q6_data(raw_data, simplify=False)
    elif args.task == TASK_Q6_SIMPLE:
        cleaned = clean_q6_data(raw_data, simplify=True)
    elif args.task == TASK_Q3:
        cleaned = clean_q3_data(raw_data)
    elif args.task == TASK_Q4:
        cleaned = clean_q4_data(raw_data)
    else:
        cleaned = raw_data
    
    print(f"\n[INFO] 清洗后: {len(cleaned)} 条")
    print_stats(cleaned, f"{args.task}_cleaned")
    
    # 3. 修复路径
    if args.fix_paths:
        cleaned = fix_image_paths(cleaned, args.scenes_dir)
    
    # 4. 划分数据集
    train, val, test = split_data(cleaned, seed=args.seed)
    print(f"\n[INFO] 划分: train={len(train)}, val={len(val)}, test={len(test)}")
    
    # 5. 类别均衡（仅对训练集）
    if args.balance != "none":
        train = balance_data(train, strategy=args.balance, seed=args.seed)
        print(f"[INFO] 均衡后训练集: {len(train)}")
        print_stats(train, f"{args.task}_train_balanced")
    
    # 6. 保存
    task_dir = os.path.join(args.output_dir, args.task)
    
    if args.format == "sharegpt":
        save_sharegpt(train, os.path.join(task_dir, f"{args.task}_train.json"))
        save_sharegpt(val, os.path.join(task_dir, f"{args.task}_val.json"))
        save_sharegpt(test, os.path.join(task_dir, f"{args.task}_test.json"))
        generate_dataset_info(task_dir, args.task)
    elif args.format == "ms_swift":
        save_ms_swift(train, os.path.join(task_dir, f"{args.task}_train.json"))
        save_ms_swift(val, os.path.join(task_dir, f"{args.task}_val.json"))
        save_ms_swift(test, os.path.join(task_dir, f"{args.task}_test.json"))
    
    # 7. 保存统计信息
    stats = {
        "task": args.task,
        "total_raw": len(raw_data),
        "total_cleaned": len(cleaned),
        "train": len(train),
        "val": len(val),
        "test": len(test),
        "balance_strategy": args.balance,
        "label_distribution": dict(Counter(
            item.get("_label", "N/A") for item in cleaned
        )),
    }
    stats_path = os.path.join(task_dir, "stats.json")
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(f"\n[DONE] 数据预处理完成！输出目录: {task_dir}")


if __name__ == "__main__":
    main()
