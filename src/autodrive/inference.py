"""推理 —— 迁移自 legacy/inference.py，改为走 ModelAdapter（支持任意模型 + LoRA）。

模式：single（单图/多视角）/ dataset（整测试集批量推理，输出 predictions.json）。
"""

from __future__ import annotations

from omegaconf import DictConfig


def run_inference(cfg: DictConfig) -> None:
    """TODO(P3): 迁移 legacy/inference.py。

      1. adapter.load(cfg)；若 cfg.model.lora_path：PeftModel.from_pretrained + merge_and_unload
      2. dataset 模式：逐条 adapter.build_messages(只含 user) -> generate -> 解码新 token
      3. 写 predictions.json（id / prediction / ground_truth / image）
      CPU 回退用于本地冒烟。
    """
    raise NotImplementedError("TODO(P3)")
