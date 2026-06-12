"""评估可视化 —— 迁移自 legacy/evaluate.py 的绘图函数（matplotlib，Agg 后端）。"""

from __future__ import annotations


def plot_confusion_matrix(cm, labels, title, save_path, figsize=(8, 6)) -> None:
    """TODO(P3): 迁移 legacy/evaluate.py::plot_confusion_matrix（归一化 + 数值标注）。"""
    raise NotImplementedError("TODO(P3)")


def plot_comparison(metrics_list: list[dict], output_dir: str) -> None:
    """TODO(P3): 迁移 legacy/evaluate.py::plot_comparison（多指标对比柱状图）。"""
    raise NotImplementedError("TODO(P3)")
