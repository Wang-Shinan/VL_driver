"""偏好数据合成 —— 为 DPO/ORPO/KTO/Reward 从 q6 标签构造 (chosen, rejected) 对。

策略：
- chosen   = 正确决策文本（ground-truth，保留原 <SPEED PATH PLAN> 包装）
- rejected = 采样一个错误决策（改变 speed 或 path 中的至少一项），确保 != chosen

产出格式对齐 trl：
- DPO/ORPO : {"prompt", "chosen", "rejected"}（含图像字段）
- KTO      : {"prompt", "completion", "label": bool}
"""

from __future__ import annotations

from omegaconf import DictConfig


def build_preference_dataset(cfg: DictConfig) -> None:
    """读 q6 sharegpt → 合成偏好对 → 写出 trl 可用的 JSON。

    TODO(P4):
      - 用 data.tasks.SPEED_LABELS / PATH_LABELS 枚举构造负样本
      - 随机改 speed 或 path（保证与正样本不同），可控制每条生成几个负样本
      - 复用 adapter 构造带图像的 prompt
    """
    raise NotImplementedError("TODO(P4)")
