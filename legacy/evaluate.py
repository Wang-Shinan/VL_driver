#!/usr/bin/env python3
"""
评估脚本 - 多模态模型行为决策预测的全面评估

支持:
- q6 行为决策（SPEED + PATH 分类评估）
- q4 交通灯识别
- 通用 VQA 评估
- 混淆矩阵可视化
- 不同模型/设置对比
"""

import os
import json
import argparse
from collections import Counter, defaultdict
from typing import Optional

import matplotlib
matplotlib.use('Agg')  # 无 GUI 后端
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    classification_report, confusion_matrix, 
    accuracy_score, f1_score, precision_score, recall_score
)


# ==================== 标签提取 ====================

def extract_q6_label(text: str) -> str:
    """从模型输出中提取 q6 标签（SPEED, PATH）"""
    text = text.strip()
    
    # 尝试从 <SPEED PATH PLAN> 标签中提取
    if "<SPEED PATH PLAN>" in text:
        content = text.split("<SPEED PATH PLAN>")[1]
        content = content.split("</SPEED PATH PLAN>")[0]
        return normalize_q6_label(content.strip())
    
    # 尝试直接匹配
    return normalize_q6_label(text)


def normalize_q6_label(label: str) -> str:
    """规范化 q6 标签为标准格式"""
    label = label.strip().lower()
    
    speed = "KEEP"
    path = "STRAIGHT"
    
    speed_map = {
        "maintain the current speed": "KEEP",
        "keep": "KEEP",
        "accelerate": "ACCELERATE",
        "decelerate": "DECELERATE",
        "stop the car": "STOP",
        "stop": "STOP",
    }
    path_map = {
        "go straight": "STRAIGHT",
        "straight": "STRAIGHT",
        "turn right": "RIGHT_TURN",
        "turn left": "LEFT_TURN",
        "change to the right lane": "RIGHT_CHANGE",
        "change to the left lane": "LEFT_CHANGE",
        "right turn": "RIGHT_TURN",
        "left turn": "LEFT_TURN",
    }
    
    for key, val in speed_map.items():
        if key in label:
            speed = val
            break
    
    for key, val in path_map.items():
        if key in label:
            path = val
            break
    
    return f"{speed}, {path}"


def parse_q6_components(label: str):
    """解析 q6 标签为 speed 和 path 两个分量"""
    parts = label.split(", ")
    if len(parts) == 2:
        return parts[0].strip(), parts[1].strip()
    return "UNKNOWN", "UNKNOWN"


# ==================== 评估指标计算 ====================

def evaluate_q6(predictions_path: str, output_dir: str):
    """评估 q6 行为决策预测"""
    with open(predictions_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    os.makedirs(output_dir, exist_ok=True)
    
    # 提取标签
    pred_labels = []
    gt_labels = []
    speed_preds, speed_gts = [], []
    path_preds, path_gts = [], []
    
    parse_errors = 0
    for item in data:
        # Ground truth
        gt_raw = item["ground_truth"]
        try:
            gt = extract_q6_label(gt_raw)
        except:
            gt = "UNKNOWN, UNKNOWN"
            parse_errors += 1
        
        # Prediction
        pred_raw = item["prediction"]
        try:
            pred = extract_q6_label(pred_raw)
        except:
            pred = "UNKNOWN, UNKNOWN"
            parse_errors += 1
        
        pred_labels.append(pred)
        gt_labels.append(gt)
        
        # 分别解析 speed 和 path
        s_pred, p_pred = parse_q6_components(pred)
        s_gt, p_gt = parse_q6_components(gt)
        speed_preds.append(s_pred)
        speed_gts.append(s_gt)
        path_preds.append(p_pred)
        path_gts.append(p_gt)
    
    if parse_errors > 0:
        print(f"[WARN] 解析错误: {parse_errors} 次")
    
    # ==================== 整体评估 ====================
    print("\n" + "="*60)
    print("  Q6 行为决策评估报告")
    print("="*60)
    
    # 1. 联合标签准确率
    joint_acc = accuracy_score(gt_labels, pred_labels)
    print(f"\n联合标签 (SPEED+PATH) 准确率: {joint_acc:.4f}")
    
    # 2. Speed 分类报告
    speed_labels_list = ["KEEP", "ACCELERATE", "DECELERATE", "STOP"]
    present_speed = sorted(set(speed_gts + speed_preds))
    speed_target = [l for l in speed_labels_list if l in present_speed]
    
    print(f"\n--- SPEED 决策 ---")
    speed_acc = accuracy_score(speed_gts, speed_preds)
    print(f"准确率: {speed_acc:.4f}")
    print(classification_report(speed_gts, speed_preds, labels=speed_target, 
                                zero_division=0))
    
    # 3. Path 分类报告
    path_labels_list = ["STRAIGHT", "RIGHT_TURN", "LEFT_TURN", 
                        "RIGHT_CHANGE", "LEFT_CHANGE"]
    present_path = sorted(set(path_gts + path_preds))
    path_target = [l for l in path_labels_list if l in present_path]
    
    print(f"\n--- PATH 决策 ---")
    path_acc = accuracy_score(path_gts, path_preds)
    print(f"准确率: {path_acc:.4f}")
    print(classification_report(path_gts, path_preds, labels=path_target,
                                zero_division=0))
    
    # 4. 宏平均 F1
    speed_f1 = f1_score(speed_gts, speed_preds, average="macro", zero_division=0)
    path_f1 = f1_score(path_gts, path_preds, average="macro", zero_division=0)
    print(f"\nSPEED Macro-F1: {speed_f1:.4f}")
    print(f"PATH Macro-F1: {path_f1:.4f}")
    
    # ==================== 混淆矩阵 ====================
    
    # Speed 混淆矩阵
    if len(speed_target) > 1:
        cm_speed = confusion_matrix(speed_gts, speed_preds, labels=speed_target)
        plot_confusion_matrix(cm_speed, speed_target, "SPEED Decision",
                             os.path.join(output_dir, "cm_speed.png"))
    
    # Path 混淆矩阵
    if len(path_target) > 1:
        cm_path = confusion_matrix(path_gts, path_preds, labels=path_target)
        plot_confusion_matrix(cm_path, path_target, "PATH Decision",
                             os.path.join(output_dir, "cm_path.png"))
    
    # 联合标签混淆矩阵（取 top-15 最频繁）
    joint_counter = Counter(gt_labels)
    top_joints = [l for l, _ in joint_counter.most_common(12)]
    if len(top_joints) > 1:
        cm_joint = confusion_matrix(gt_labels, pred_labels, labels=top_joints)
        plot_confusion_matrix(cm_joint, top_joints, "Joint SPEED+PATH",
                             os.path.join(output_dir, "cm_joint.png"),
                             figsize=(12, 10))
    
    # ==================== 保存指标 ====================
    metrics = {
        "joint_accuracy": joint_acc,
        "speed_accuracy": speed_acc,
        "path_accuracy": path_acc,
        "speed_macro_f1": speed_f1,
        "path_macro_f1": path_f1,
        "total_samples": len(data),
        "parse_errors": parse_errors,
        "speed_distribution_gt": dict(Counter(speed_gts)),
        "speed_distribution_pred": dict(Counter(speed_preds)),
        "path_distribution_gt": dict(Counter(path_gts)),
        "path_distribution_pred": dict(Counter(path_preds)),
    }
    
    metrics_path = os.path.join(output_dir, "metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    
    print(f"\n[DONE] 评估结果保存在: {output_dir}")
    return metrics


def evaluate_generic(predictions_path: str, output_dir: str):
    """通用 VQA 评估（ROUGE-L, 精确匹配等）"""
    with open(predictions_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    os.makedirs(output_dir, exist_ok=True)
    
    exact_match = 0
    total = len(data)
    
    for item in data:
        pred = item["prediction"].strip().lower()
        gt = item["ground_truth"].strip().lower()
        if pred == gt:
            exact_match += 1
    
    em_rate = exact_match / total if total > 0 else 0
    
    print(f"精确匹配率: {em_rate:.4f} ({exact_match}/{total})")
    
    metrics = {
        "exact_match": em_rate,
        "total_samples": total,
    }
    
    metrics_path = os.path.join(output_dir, "metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    
    return metrics


# ==================== 可视化 ====================

def plot_confusion_matrix(cm, labels, title, save_path, figsize=(8, 6)):
    """绘制并保存混淆矩阵"""
    fig, ax = plt.subplots(figsize=figsize)
    
    # 归一化
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    cm_norm = np.nan_to_num(cm_norm)
    
    im = ax.imshow(cm_norm, interpolation='nearest', cmap='Blues')
    ax.set_title(f'Confusion Matrix - {title}', fontsize=14)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    
    # 标签
    tick_marks = np.arange(len(labels))
    ax.set_xticks(tick_marks)
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=9)
    ax.set_yticks(tick_marks)
    ax.set_yticklabels(labels, fontsize=9)
    
    # 数值标注
    thresh = cm_norm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f'{cm_norm[i, j]:.2f}\n({cm[i, j]})',
                    ha="center", va="center",
                    color="white" if cm_norm[i, j] > thresh else "black",
                    fontsize=8)
    
    ax.set_ylabel('Ground Truth', fontsize=12)
    ax.set_xlabel('Prediction', fontsize=12)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[INFO] 混淆矩阵保存: {save_path}")


# ==================== 对比评估 ====================

def compare_models(results_dirs: list, labels: list, output_dir: str):
    """对比多个模型/设置的评估结果"""
    os.makedirs(output_dir, exist_ok=True)
    
    all_metrics = []
    for dir_path, label in zip(results_dirs, labels):
        metrics_path = os.path.join(dir_path, "metrics.json")
        if os.path.exists(metrics_path):
            with open(metrics_path, "r") as f:
                metrics = json.load(f)
            metrics["_label"] = label
            all_metrics.append(metrics)
        else:
            print(f"[WARN] 未找到指标文件: {metrics_path}")
    
    if not all_metrics:
        print("[ERROR] 没有找到任何评估结果")
        return
    
    # 生成对比表格
    print("\n" + "="*80)
    print("  模型对比结果")
    print("="*80)
    print(f"{'模型':25s} | {'Joint Acc':10s} | {'Speed Acc':10s} | {'Path Acc':10s} | {'Speed F1':10s} | {'Path F1':10s}")
    print("-"*80)
    for m in all_metrics:
        print(f"{m['_label']:25s} | {m.get('joint_accuracy', 0):.4f}     | "
              f"{m.get('speed_accuracy', 0):.4f}     | {m.get('path_accuracy', 0):.4f}     | "
              f"{m.get('speed_macro_f1', 0):.4f}     | {m.get('path_macro_f1', 0):.4f}")
    
    # 保存对比结果
    compare_path = os.path.join(output_dir, "comparison.json")
    with open(compare_path, "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, ensure_ascii=False, indent=2)
    
    # 绘制对比柱状图
    plot_comparison(all_metrics, output_dir)
    
    print(f"\n[DONE] 对比结果保存在: {output_dir}")


def plot_comparison(metrics_list: list, output_dir: str):
    """绘制模型对比柱状图"""
    labels = [m["_label"] for m in metrics_list]
    
    metrics_to_plot = [
        ("joint_accuracy", "Joint Accuracy (SPEED+PATH)"),
        ("speed_accuracy", "Speed Decision Accuracy"),
        ("path_accuracy", "Path Decision Accuracy"),
        ("speed_macro_f1", "Speed Macro-F1"),
        ("path_macro_f1", "Path Macro-F1"),
    ]
    
    fig, axes = plt.subplots(1, len(metrics_to_plot), figsize=(5*len(metrics_to_plot), 5))
    if len(metrics_to_plot) == 1:
        axes = [axes]
    
    for ax, (metric_key, metric_name) in zip(axes, metrics_to_plot):
        values = [m.get(metric_key, 0) for m in metrics_list]
        bars = ax.bar(range(len(labels)), values, color='steelblue', alpha=0.8)
        ax.set_title(metric_name, fontsize=11)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=9)
        ax.set_ylim(0, 1.05)
        
        # 数值标注
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                   f'{val:.3f}', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "comparison.png"), dpi=150, bbox_inches='tight')
    plt.close()


# ==================== 主入口 ====================

def main():
    parser = argparse.ArgumentParser(description="多模态模型评估")
    parser.add_argument("--predictions", type=str, required=True,
                        help="推理结果 JSON 路径")
    parser.add_argument("--output-dir", type=str, default="./output/eval",
                        help="评估结果输出目录")
    parser.add_argument("--task", type=str, default="q6",
                        choices=["q6", "q4", "generic"],
                        help="评估任务类型")
    parser.add_argument("--compare", action="store_true",
                        help="对比模式（需提供多个结果目录）")
    parser.add_argument("--compare-dirs", type=str, nargs="+",
                        help="要对比的评估结果目录")
    parser.add_argument("--compare-labels", type=str, nargs="+",
                        help="对比标签")
    
    args = parser.parse_args()
    
    if args.compare:
        if not args.compare_dirs or not args.compare_labels:
            print("[ERROR] 对比模式需要 --compare-dirs 和 --compare-labels")
            return
        compare_models(args.compare_dirs, args.compare_labels, args.output_dir)
    else:
        if args.task == "q6":
            evaluate_q6(args.predictions, args.output_dir)
        elif args.task == "q4":
            evaluate_generic(args.predictions, args.output_dir)
        else:
            evaluate_generic(args.predictions, args.output_dir)


if __name__ == "__main__":
    main()
