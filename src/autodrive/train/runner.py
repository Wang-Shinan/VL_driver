"""训练分发器 —— 按 cfg.train.algo 路由到 SFT / RLHF / reward。

algo: sft | dpo | orpo | kto | reward
"""

from __future__ import annotations

from omegaconf import DictConfig


def run_training(cfg: DictConfig) -> None:
    algo = cfg.train.algo
    if algo == "sft":
        from autodrive.train.sft import train_sft
        return train_sft(cfg)
    if algo in ("dpo", "orpo", "kto"):
        from autodrive.train.rlhf import train_preference
        return train_preference(cfg)
    if algo == "reward":
        from autodrive.train.reward import train_reward
        return train_reward(cfg)
    raise ValueError(f"未知训练算法: {algo!r}（可选 sft|dpo|orpo|kto|reward）")
