"""偏好类 RLHF —— DPO / ORPO / KTO，基于 trl。

复用与 SFT 相同的 ModelAdapter 加载与 PEFT 配置；数据来自 data/preference.py。
PPO 作为 stretch goal，暂不实现（见文末 TODO）。
"""

from __future__ import annotations

from autodrive.data.collator import collate_multimodal
from autodrive.data.visual import build_visual_sample
from omegaconf import DictConfig
from torch.utils.data import Dataset


def train_preference(cfg: DictConfig) -> None:
    """Reference-free ORPO-style preference tuning for multimodal q6.

    DPO needs a reference VLM and is too tight for 24GB cards here. This
    lightweight implementation keeps the important preference signal: maximize
    the chosen answer while penalizing cases where the rejected answer is more
    likely than the chosen one.
    """
    if str(cfg.train.algo) != "orpo":
        raise NotImplementedError("当前轻量偏好训练先支持 ORPO；DPO/KTO 待大显存或文本化后再跑")

    import math
    import os
    from pathlib import Path

    import torch
    import torch.nn.functional as F
    from peft import PeftModel, get_peft_model
    from torch.utils.data import DataLoader
    from tqdm.auto import tqdm

    from autodrive.config import save_config
    from autodrive.data.preference import build_q6_pref
    from autodrive.models import get_adapter
    from autodrive.peft_methods import build_peft_config

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    pref_path = Path(str(cfg.train.get("preference_data", ""))).expanduser()
    if not pref_path.exists():
        pref_path = build_q6_pref(cfg)

    adapter = get_adapter(str(cfg.model.adapter))
    model, processor = adapter.load(cfg)
    init_lora = cfg.model.get("init_lora_path")
    if init_lora:
        model = PeftModel.from_pretrained(model, str(Path(str(init_lora)).expanduser()), is_trainable=True)
    else:
        peft_cfg = build_peft_config(cfg, adapter.default_lora_targets)
        if peft_cfg is not None:
            model = get_peft_model(model, peft_cfg)
    if hasattr(model, "print_trainable_parameters"):
        model.print_trainable_parameters()
    if bool(cfg.train.get("gradient_checkpointing", True)):
        model.gradient_checkpointing_enable()
        if hasattr(model, "config"):
            model.config.use_cache = False
    model.train()

    dataset = PreferenceDataset(str(pref_path), cfg, adapter, processor)
    if len(dataset) == 0:
        raise ValueError(f"偏好数据为空: {pref_path}")
    loader = DataLoader(
        dataset,
        batch_size=int(cfg.train.batch_size),
        shuffle=True,
        collate_fn=collate_preference,
        num_workers=int(cfg.train.get("dataloader_num_workers", 0)),
        pin_memory=bool(cfg.train.get("dataloader_pin_memory", False)),
    )

    out = Path(str(cfg.train.output_dir)).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    save_config(cfg, out / "resolved_config.yaml")
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg.train.lr))
    max_steps = int(cfg.train.get("max_steps", -1))
    epochs = float(cfg.train.epochs)
    grad_accum = int(cfg.train.grad_accum)
    total_steps = max_steps if max_steps > 0 else math.ceil(len(loader) * epochs / grad_accum)
    beta = float(cfg.train.get("beta", 0.1))
    update_step = 0
    micro_step = 0
    optimizer.zero_grad(set_to_none=True)
    progress = tqdm(total=total_steps)
    while update_step < total_steps:
        for batch in loader:
            chosen = _to_device(batch["chosen"], model.device)
            rejected = _to_device(batch["rejected"], model.device)
            chosen_loss = model(**chosen).loss
            rejected_loss = model(**rejected).loss
            chosen_logp = -chosen_loss
            rejected_logp = -rejected_loss
            loss = chosen_loss - beta * F.logsigmoid(chosen_logp - rejected_logp)
            (loss / grad_accum).backward()
            micro_step += 1
            if micro_step % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg.train.get("max_grad_norm", 1.0)))
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                update_step += 1
                progress.update(1)
            if update_step and update_step % int(cfg.train.get("logging_steps", 5)) == 0:
                progress.set_postfix(
                    loss=f"{float(loss.detach().cpu()):.4f}",
                    chosen=f"{float(chosen_loss.detach().cpu()):.4f}",
                    rejected=f"{float(rejected_loss.detach().cpu()):.4f}",
                )
            if update_step >= total_steps:
                break
    progress.close()
    model.save_pretrained(str(out / "final"))
    processor.save_pretrained(str(out / "final"))
    print(f"[DONE] ORPO 模型已保存: {out / 'final'}")


class PreferenceDataset(Dataset):
    def __init__(self, data_path: str, cfg, adapter, processor):
        import json
        from pathlib import Path

        self.data = json.loads(Path(data_path).expanduser().read_text(encoding="utf-8"))
        self.cfg = cfg
        self.adapter = adapter
        self.processor = processor

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> dict:
        item = self.data[idx]
        visual = build_visual_sample(item, self.cfg)
        chosen_messages = self.adapter.build_messages(item["prompt"], visual, item["chosen"])
        rejected_messages = self.adapter.build_messages(item["prompt"], visual, item["rejected"])
        return {
            "chosen": self.adapter.encode(self.processor, chosen_messages, int(self.cfg.train.max_length), True),
            "rejected": self.adapter.encode(self.processor, rejected_messages, int(self.cfg.train.max_length), True),
        }


def collate_preference(features: list[dict]) -> dict:
    return {
        "chosen": collate_multimodal([x["chosen"] for x in features]),
        "rejected": collate_multimodal([x["rejected"] for x in features]),
    }


def _to_device(batch: dict, device) -> dict:
    out = {}
    for key, value in batch.items():
        if hasattr(value, "to"):
            out[key] = value.to(device)
        else:
            out[key] = value
    return out


# TODO(stretch): PPO —— trl.PPOTrainer + reward.py 训练出的 reward model。
#   多模态 PPO 较脆弱、算力大，确认偏好类方法跑通后再考虑。
