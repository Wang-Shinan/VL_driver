"""对比实验运行器 —— 迁移自 legacy/run_experiments.py，改为配置驱动。

一个实验组 = 一组 (model × peft × algo) 配置；逐个跑 prepare→train→infer→eval，
最后汇总 compare。实验定义从 configs/experiments/*.yaml 读取，而非硬编码 dict。
"""

from __future__ import annotations

from omegaconf import DictConfig


def run_experiment(cfg: DictConfig) -> None:
    """TODO(P5): 读取实验组配置，遍历子实验内部调用各阶段函数（非 subprocess），
    复用 train.run_training / inference.run_inference / eval.* 并汇总 compare_models。
    """
    raise NotImplementedError("TODO(P5)")
