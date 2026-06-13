"""评估指标 —— 迁移自 legacy/evaluate.py，复用 data/labels.py（不再自带副本）。

q6: 联合准确率 + SPEED/PATH 分别的 accuracy / macro-F1 / 分类报告 + 混淆矩阵。
q4/generic: 精确匹配率。
多模型对比：读各 eval 目录的 metrics.json 汇总成表 + 对比柱状图。
"""

from __future__ import annotations


def evaluate_q6(predictions_path: str, output_dir: str) -> dict:
    """TODO(P3): 迁移 legacy/evaluate.py::evaluate_q6。

    """
    import json
    from collections import Counter
    from pathlib import Path

    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

    from autodrive.data.labels import (
        PATH_LABELS,
        SPEED_LABELS,
        UNPARSED,
        extract_q6_label,
        parse_q6_components,
    )
    from autodrive.eval.plots import plot_confusion_matrix

    data = json.loads(Path(predictions_path).read_text(encoding="utf-8"))
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    pred_labels, gt_labels, speed_preds, speed_gts, path_preds, path_gts = [], [], [], [], [], []
    parse_errors = 0  # 预测中 SPEED 或 PATH 无法解析（占位词/乱码/空）的条数
    for item in data:
        # GT 用宽容模式（标注永远规范）；预测用严格模式（不兜底，暴露真实失败）
        gt = extract_q6_label(item.get("ground_truth", ""))
        pred = extract_q6_label(item.get("prediction", ""), strict=True)
        sp, pp = parse_q6_components(pred)
        sg, pg = parse_q6_components(gt)
        if sp == UNPARSED or pp == UNPARSED:
            parse_errors += 1
        pred_labels.append(pred)
        gt_labels.append(gt)
        speed_preds.append(sp)
        speed_gts.append(sg)
        path_preds.append(pp)
        path_gts.append(pg)

    joint_acc = accuracy_score(gt_labels, pred_labels) if gt_labels else 0.0
    speed_acc = accuracy_score(speed_gts, speed_preds) if speed_gts else 0.0
    path_acc = accuracy_score(path_gts, path_preds) if path_gts else 0.0
    # macro-F1 只在真实类别上平均；UNPARSED 预测会拉低对应真值类的 recall，但不自成一类
    speed_f1 = f1_score(speed_gts, speed_preds, labels=SPEED_LABELS, average="macro", zero_division=0) if speed_gts else 0.0
    path_f1 = f1_score(path_gts, path_preds, labels=PATH_LABELS, average="macro", zero_division=0) if path_gts else 0.0
    # 混淆矩阵把 UNPARSED 作为额外一列显示，便于看失败去了哪
    speed_target = [x for x in SPEED_LABELS if x in set(speed_gts + speed_preds)]
    if UNPARSED in speed_preds:
        speed_target.append(UNPARSED)
    path_target = [x for x in PATH_LABELS if x in set(path_gts + path_preds)]
    if UNPARSED in path_preds:
        path_target.append(UNPARSED)
    if len(speed_target) > 1:
        plot_confusion_matrix(confusion_matrix(speed_gts, speed_preds, labels=speed_target), speed_target,
                              "SPEED Decision", out / "cm_speed.png")
    if len(path_target) > 1:
        plot_confusion_matrix(confusion_matrix(path_gts, path_preds, labels=path_target), path_target,
                              "PATH Decision", out / "cm_path.png")
    top_joints = [x for x, _ in Counter(gt_labels).most_common(12)]
    if len(top_joints) > 1:
        plot_confusion_matrix(confusion_matrix(gt_labels, pred_labels, labels=top_joints), top_joints,
                              "Joint SPEED+PATH", out / "cm_joint.png", figsize=(12, 10))
    metrics = {
        "joint_accuracy": joint_acc,
        "speed_accuracy": speed_acc,
        "path_accuracy": path_acc,
        "speed_macro_f1": speed_f1,
        "path_macro_f1": path_f1,
        "total_samples": len(data),
        "parse_errors": parse_errors,
        "parse_failure_rate": parse_errors / len(data) if data else 0.0,
        "unparsed_speed": speed_preds.count(UNPARSED),
        "unparsed_path": path_preds.count(UNPARSED),
        "speed_distribution_gt": dict(Counter(speed_gts)),
        "speed_distribution_pred": dict(Counter(speed_preds)),
        "path_distribution_gt": dict(Counter(path_gts)),
        "path_distribution_pred": dict(Counter(path_preds)),
        "speed_report": classification_report(speed_gts, speed_preds, labels=speed_target, zero_division=0, output_dict=True),
        "path_report": classification_report(path_gts, path_preds, labels=path_target, zero_division=0, output_dict=True),
    }
    for label in SPEED_LABELS:
        metrics[f"speed_recall_{label.lower()}"] = metrics["speed_report"].get(label, {}).get("recall", 0.0)
    for label in PATH_LABELS:
        metrics[f"path_recall_{label.lower()}"] = metrics["path_report"].get(label, {}).get("recall", 0.0)
    (out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DONE] Q6 评估: joint_acc={joint_acc:.4f}, speed_f1={speed_f1:.4f}, "
          f"path_f1={path_f1:.4f}, parse_fail={parse_errors}/{len(data)}")
    return metrics


def evaluate_generic(predictions_path: str, output_dir: str) -> dict:
    """TODO(P3): 精确匹配评估（q4/通用）。"""
    import json
    from pathlib import Path

    data = json.loads(Path(predictions_path).read_text(encoding="utf-8"))
    total = len(data)
    exact = sum(
        1 for item in data
        if item.get("prediction", "").strip().lower() == item.get("ground_truth", "").strip().lower()
    )
    metrics = {"exact_match": exact / total if total else 0.0, "total_samples": total}
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    return metrics


def compare_models(results_dirs: list[str], labels: list[str], output_dir: str) -> None:
    """TODO(P3): 汇总多个 metrics.json -> 对比表 + comparison.png。"""
    import json
    from pathlib import Path

    if labels is None or len(labels) != len(results_dirs):
        raise ValueError("--compare-labels 数量必须与 --compare-dirs 一致")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for d, label in zip(results_dirs, labels):
        path = Path(d) / "metrics.json"
        if path.exists():
            item = json.loads(path.read_text(encoding="utf-8"))
            item["_label"] = label
            rows.append(item)
        else:
            print(f"[WARN] 未找到指标文件: {path}")
    if not rows:
        raise FileNotFoundError("没有找到任何 metrics.json")
    (out / "comparison.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    from autodrive.eval.plots import plot_comparison

    plot_comparison(rows, str(out))
    print(f"[DONE] 对比完成: {out}")
