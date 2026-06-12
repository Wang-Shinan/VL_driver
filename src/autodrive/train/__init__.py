"""训练层：统一 SFT + 偏好类 RLHF（DPO/ORPO/KTO）+ reward model。

入口 `run_training(cfg)` 按 cfg.train.algo 分发到对应训练器。
"""

from autodrive.train.runner import run_training

__all__ = ["run_training"]
