"""评估可视化 —— 迁移自 legacy/evaluate.py 的绘图函数（matplotlib，Agg 后端）。"""

from __future__ import annotations


def plot_confusion_matrix(cm, labels, title, save_path, figsize=(8, 6)) -> None:
    """TODO(P3): 迁移 legacy/evaluate.py::plot_confusion_matrix（归一化 + 数值标注）。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, ax = plt.subplots(figsize=figsize)
    denom = cm.sum(axis=1)[:, np.newaxis]
    cm_norm = np.divide(cm.astype(float), denom, out=np.zeros_like(cm, dtype=float), where=denom != 0)
    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues")
    ax.set_title(f"Confusion Matrix - {title}", fontsize=14)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ticks = np.arange(len(labels))
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=9)
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels, fontsize=9)
    thresh = cm_norm.max() / 2 if cm_norm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm_norm[i, j]:.2f}\n({cm[i, j]})", ha="center", va="center",
                    color="white" if cm_norm[i, j] > thresh else "black", fontsize=8)
    ax.set_ylabel("Ground Truth")
    ax.set_xlabel("Prediction")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_comparison(metrics_list: list[dict], output_dir: str) -> None:
    """TODO(P3): 迁移 legacy/evaluate.py::plot_comparison（多指标对比柱状图）。"""
    from pathlib import Path
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [m["_label"] for m in metrics_list]
    metrics_to_plot = [
        ("speed_macro_f1", "Speed Macro-F1"),
        ("path_macro_f1", "Path Macro-F1"),
        ("parse_failure_rate", "Parse Failure"),
        ("joint_accuracy", "Joint Accuracy"),
        ("speed_recall_accelerate", "ACCEL Recall"),
        ("path_recall_left_change", "Left Change Recall"),
    ]
    fig, axes = plt.subplots(1, len(metrics_to_plot), figsize=(5 * len(metrics_to_plot), 5))
    if len(metrics_to_plot) == 1:
        axes = [axes]
    for ax, (key, title) in zip(axes, metrics_to_plot):
        values = [m.get(key, 0) for m in metrics_list]
        bars = ax.bar(range(len(labels)), values, color="steelblue", alpha=0.85)
        ax.set_title(title, fontsize=11)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=9)
        ax.set_ylim(0, 1.05)
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01, f"{val:.3f}",
                    ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    plt.savefig(Path(output_dir) / "comparison.png", dpi=150, bbox_inches="tight")
    plt.close()
