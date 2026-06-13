"""统一 SFT 训练器 —— 合并 legacy/train_q6.py 与 legacy/train_transformers_peft.py。

正确性基准取 train_q6.py（assistant-only loss mask、多视角、本地路径解析、
custom_collate_fn）；吸收 train_transformers_peft.py 的可配置 LoRA-target / 完整 arg 面。
全程由 config 驱动，模型相关部分委托给 ModelAdapter，PEFT 委托给 peft_methods。
"""

from __future__ import annotations

from omegaconf import DictConfig


def train_sft(cfg: DictConfig) -> None:
    """SFT 主流程。

    """
    import os
    from pathlib import Path

    import torch
    from transformers import Trainer, TrainingArguments
    from peft import get_peft_model

    from autodrive.config import save_config
    from autodrive.data.collator import collate_multimodal
    from autodrive.data.dataset import SuScapeSFTDataset
    from autodrive.models import get_adapter
    from autodrive.peft_methods import build_peft_config

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    adapter = get_adapter(str(cfg.model.adapter))
    model, processor = adapter.load(cfg)
    peft_cfg = build_peft_config(cfg, adapter.default_lora_targets)
    if peft_cfg is not None:
        model = get_peft_model(model, peft_cfg)
        model.print_trainable_parameters()
    if bool(cfg.train.get("gradient_checkpointing", True)):
        model.gradient_checkpointing_enable()
        if hasattr(model, "config"):
            model.config.use_cache = False

    task = str(cfg.data.task)
    data_root = Path(str(cfg.data.data_root)).expanduser() / task
    train_path = data_root / f"{task}_train.json"
    val_path = data_root / f"{task}_val.json"
    if not train_path.exists():
        raise FileNotFoundError(f"找不到训练集，请先运行 prepare: {train_path}")
    train_ds = SuScapeSFTDataset(str(train_path), cfg, adapter, processor, for_training=True)
    do_eval = bool(cfg.train.get("eval_during_training", False))
    val_ds = SuScapeSFTDataset(str(val_path), cfg, adapter, processor, for_training=True) if do_eval and val_path.exists() else None

    out = Path(str(cfg.train.output_dir)).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    save_config(cfg, out / "resolved_config.yaml")
    args_kwargs = dict(
        output_dir=str(out),
        num_train_epochs=float(cfg.train.epochs),
        max_steps=int(cfg.train.get("max_steps", -1)),
        per_device_train_batch_size=int(cfg.train.batch_size),
        gradient_accumulation_steps=int(cfg.train.grad_accum),
        learning_rate=float(cfg.train.lr),
        warmup_ratio=float(cfg.train.get("warmup_ratio", 0.05)),
        bf16=torch.cuda.is_available() and str(cfg.model.get("dtype", "bf16")).lower() in ("bf16", "bfloat16"),
        fp16=torch.cuda.is_available() and str(cfg.model.get("dtype", "")).lower() in ("fp16", "float16"),
        logging_steps=int(cfg.train.get("logging_steps", 5)),
        save_strategy="no",
        eval_strategy="epoch" if val_ds else "no",
        save_total_limit=1,
        gradient_checkpointing=bool(cfg.train.get("gradient_checkpointing", True)),
        report_to="none",
        remove_unused_columns=False,
        dataloader_num_workers=int(cfg.train.get("dataloader_num_workers", 0)),
        dataloader_pin_memory=bool(cfg.train.get("dataloader_pin_memory", False)),
    )
    try:
        training_args = TrainingArguments(**args_kwargs)
    except TypeError:
        args_kwargs["evaluation_strategy"] = args_kwargs.pop("eval_strategy")
        training_args = TrainingArguments(**args_kwargs)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collate_multimodal,
        processing_class=processor,
    )
    print("[INFO] 开始 SFT 训练")
    trainer.train()
    trainer.save_model(str(out / "final"))
    processor.save_pretrained(str(out / "final"))
    print(f"[DONE] 模型已保存: {out / 'final'}")
