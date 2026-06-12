"""模型适配器层 —— 框架的可插拔核心。

每个 VLM 用一个 :class:`~autodrive.models.base.ModelAdapter` 子类封装其全部差异
（模型类、processor、message 构造、vision-info 提取、LoRA target、loss-mask marker）。
训练 / 推理 / 评估只依赖抽象基类，因此切换模型 = 换一个 adapter，核心代码零改动。

导入各 adapter 模块即完成注册（见各文件底部的 ``@MODELS.register``）。
"""

from autodrive.models.base import MODELS, ModelAdapter, get_adapter

# 导入以触发注册（即使未直接引用也要 import）
from autodrive.models import qwen2_5_vl  # noqa: F401,E402
from autodrive.models import deepseek_vl  # noqa: F401,E402
from autodrive.models import gemma3n  # noqa: F401,E402
from autodrive.models import kimi_vl  # noqa: F401,E402

__all__ = ["MODELS", "ModelAdapter", "get_adapter"]
