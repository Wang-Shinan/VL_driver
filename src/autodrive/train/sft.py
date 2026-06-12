"""统一 SFT 训练器 —— 合并 legacy/train_q6.py 与 legacy/train_transformers_peft.py。

正确性基准取 train_q6.py（assistant-only loss mask、多视角、本地路径解析、
custom_collate_fn）；吸收 train_transformers_peft.py 的可配置 LoRA-target / 完整 arg 面。
全程由 config 驱动，模型相关部分委托给 ModelAdapter，PEFT 委托给 peft_methods。
"""

from __future__ import annotations

from omegaconf import DictConfig


def train_sft(cfg: DictConfig) -> None:
    """SFT 主流程。

    TODO(P2):
      1. adapter = get_adapter(cfg.model.adapter); model, processor = adapter.load(cfg)
      2. peft_cfg = build_peft_config(cfg, adapter.default_lora_targets); model = get_peft_model(...)
      3. train_ds/val_ds = SuScapeSFTDataset(..., adapter, processor)
      4. TrainingArguments(由 cfg.train 映射) + Trainer(data_collator=collate_multimodal)
      5. trainer.train(); 保存到 cfg.train.output_dir/final
    """
    raise NotImplementedError("TODO(P2)")
