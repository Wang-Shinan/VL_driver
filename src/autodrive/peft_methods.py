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

from omegaconf import DictConfig

from autodrive.registry import Registry

PEFT_BUILDERS: Registry = Registry("peft")


def build_peft_config(cfg: DictConfig, default_targets: list[str]):
    """按 cfg.peft.method 取对应 builder，生成 PeftConfig（method='none' 时返回 None）。

    """
    method = str(cfg.peft.method).lower()
    if method == "none":
        return None
    targets = cfg.peft.target_modules or default_targets
    if method in ("lora", "qlora", "dora"):
        from peft import LoraConfig, TaskType

        kwargs = {}
        if method == "dora":
            kwargs["use_dora"] = True
        return LoraConfig(
            r=int(cfg.peft.rank),
            lora_alpha=int(cfg.peft.alpha),
            target_modules=list(targets),
            lora_dropout=float(cfg.peft.dropout),
            bias="none",
            task_type=TaskType.CAUSAL_LM,
            **kwargs,
        )
    if method == "ia3":
        from peft import IA3Config, TaskType

        return IA3Config(
            target_modules=list(targets),
            feedforward_modules=["down_proj"],
            task_type=TaskType.CAUSAL_LM,
        )
    raise ValueError(f"未知 PEFT 方法: {method}")


def quantization_config_for(cfg: DictConfig):
    """QLoRA：返回 4-bit BitsAndBytesConfig；非量化方法返回 None。
    """

    if str(cfg.peft.method).lower() != "qlora":
        return None
    import torch
    from transformers import BitsAndBytesConfig

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
