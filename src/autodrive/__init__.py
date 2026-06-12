"""autodrive —— 自动驾驶多模态微调实验框架。

核心理念：模型（ModelAdapter）、PEFT 方法、训练算法（SFT/RLHF）全部通过注册表
注册、由 YAML 配置选择，从而让 `模型 × PEFT × 算法` 自由组合做对比实验。

子包：
- ``autodrive.models``  : ModelAdapter 抽象与各 VLM 适配器（架构核心）
- ``autodrive.data``    : 数据准备、标签规范化、SFT/偏好数据集
- ``autodrive.train``   : 统一 SFT 训练器 + RLHF（DPO/ORPO/KTO）+ reward model
- ``autodrive.eval``    : 指标与可视化
- ``autodrive.config``  : OmegaConf 配置加载与合并
- ``autodrive.registry``: 通用注册表
- ``autodrive.cli``     : 单一命令行入口
"""

__version__ = "0.1.0"
