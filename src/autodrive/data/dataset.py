"""Torch datasets for SFT and inference."""

from __future__ import annotations

import json
from pathlib import Path

from torch.utils.data import Dataset

from autodrive.data.visual import build_visual_sample


class SuScapeSFTDataset(Dataset):
    def __init__(self, data_path: str, cfg, adapter, processor, for_training: bool = True):
        self.data = json.loads(Path(data_path).expanduser().read_text(encoding="utf-8"))
        self.cfg = cfg
        self.adapter = adapter
        self.processor = processor
        self.for_training = for_training

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> dict:
        item = self.data[idx]
        user_text = item["conversations"][0]["value"]
        if not bool(self.cfg.data.get("use_text", True)):
            user_text = "Analyze the driving scene and predict the SPEED and PATH plan."
        visual = build_visual_sample(item, self.cfg)
        assistant = item["conversations"][1]["value"] if self.for_training else None
        messages = self.adapter.build_messages(user_text, visual, assistant)
        return self.adapter.encode(self.processor, messages, int(self.cfg.train.max_length), self.for_training)
