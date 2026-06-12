"""评估指标 —— 迁移自 legacy/evaluate.py，复用 data/labels.py（不再自带副本）。

q6: 联合准确率 + SPEED/PATH 分别的 accuracy / macro-F1 / 分类报告 + 混淆矩阵。
q4/generic: 精确匹配率。
多模型对比：读各 eval 目录的 metrics.json 汇总成表 + 对比柱状图。
"""

from __future__ import annotations


def evaluate_q6(predictions_path: str, output_dir: str) -> dict:
    """TODO(P3): 迁移 legacy/evaluate.py::evaluate_q6。

    标签提取改调 autodrive.data.labels.extract_q6_label / parse_q6_components。
    """
    raise NotImplementedError("TODO(P3)")


def evaluate_generic(predictions_path: str, output_dir: str) -> dict:
    """TODO(P3): 精确匹配评估（q4/通用）。"""
    raise NotImplementedError("TODO(P3)")


def compare_models(results_dirs: list[str], labels: list[str], output_dir: str) -> None:
    """TODO(P3): 汇总多个 metrics.json -> 对比表 + comparison.png。"""
    raise NotImplementedError("TODO(P3)")
