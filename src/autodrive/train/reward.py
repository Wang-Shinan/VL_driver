"""Reward model 训练 —— 基于 trl.RewardTrainer。

输入：data/preference.py 合成的 (chosen, rejected) 对。
产出：可供（未来）PPO 使用、也可单独评估的奖励模型。
"""

from __future__ import annotations

from omegaconf import DictConfig


def train_reward(cfg: DictConfig) -> None:
    """TODO(P4): AutoModelForSequenceClassification(num_labels=1) + trl.RewardTrainer。"""
    raise NotImplementedError("TODO(P4)")
