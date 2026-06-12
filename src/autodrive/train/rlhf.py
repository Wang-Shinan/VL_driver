"""偏好类 RLHF —— DPO / ORPO / KTO，基于 trl。

复用与 SFT 相同的 ModelAdapter 加载与 PEFT 配置；数据来自 data/preference.py。
PPO 作为 stretch goal，暂不实现（见文末 TODO）。
"""

from __future__ import annotations

from omegaconf import DictConfig


def train_preference(cfg: DictConfig) -> None:
    """DPO/ORPO/KTO 训练。

    TODO(P4):
      - algo == dpo  -> trl.DPOTrainer + DPOConfig
      - algo == orpo -> trl.ORPOTrainer + ORPOConfig（单模型、无 ref）
      - algo == kto  -> trl.KTOTrainer + KTOConfig（unpaired 标签）
      - 载入 data/preference 产出的数据集；模型/PEFT 同 sft.py
    """
    raise NotImplementedError("TODO(P4)")


# TODO(stretch): PPO —— trl.PPOTrainer + reward.py 训练出的 reward model。
#   多模态 PPO 较脆弱、算力大，确认偏好类方法跑通后再考虑。
