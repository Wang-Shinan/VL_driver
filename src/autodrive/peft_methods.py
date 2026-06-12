"""PEFT 方法注册表 —— 让 LoRA / QLoRA / DoRA / IA³ 由 config 一行切换。

config 中::

    peft:
      method: dora        # lora | qlora | dora | ia3 | none
      rank: 32
      alpha: 64
      dropout: 0.05
      target_modules: null   # null 时取 adapter.default_lora_targets

`build_peft_config` 返回一个 `peft.PeftConfig`；QLoRA 还需要在模型加载时传
`BitsAndBytesConfig`，由 `quantization_config_for` 提供。
"""

from __future__ import annotations

from typing import Optional

from omegaconf import DictConfig

from autodrive.registry import Registry

PEFT_BUILDERS: Registry = Registry("peft")


def build_peft_config(cfg: DictConfig, default_targets: list[str]):
    """按 cfg.peft.method 取对应 builder，生成 PeftConfig（method='none' 时返回 None）。

    TODO(P2):
      - lora : peft.LoraConfig(r, lora_alpha, target_modules, lora_dropout, task_type=CAUSAL_LM)
      - qlora: 同 lora（量化在加载侧），见 quantization_config_for
      - dora : LoraConfig(..., use_dora=True)
      - ia3  : peft.IA3Config(target_modules, feedforward_modules)
    """
    raise NotImplementedError("TODO(P2)")


def quantization_config_for(cfg: DictConfig):
    """QLoRA：返回 4-bit BitsAndBytesConfig；非量化方法返回 None。

    TODO(P2): nf4 + bf16 compute dtype + double_quant
    """
    raise NotImplementedError("TODO(P2)")
