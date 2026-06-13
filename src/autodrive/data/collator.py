"""Collators for multimodal batches."""

from __future__ import annotations

import torch


def collate_multimodal(features: list[dict]) -> dict:
    batch = {}
    for key in features[0].keys():
        vals = [f[key] for f in features]
        if key in ("pixel_values", "image_grid_thw", "video_grid_thw"):
            try:
                batch[key] = torch.cat(vals, dim=0)
            except Exception:
                batch[key] = vals[0] if len(vals) == 1 else vals
        elif key == "labels":
            batch[key] = _pad_1d(vals, -100)
        elif key == "input_ids":
            pad_id = 0
            batch[key] = _pad_1d(vals, pad_id)
        elif key in ("attention_mask", "mm_token_type_ids"):
            batch[key] = _pad_1d(vals, 0)
        else:
            try:
                batch[key] = torch.stack(vals)
            except Exception:
                batch[key] = vals
    return batch


def _pad_1d(vals: list[torch.Tensor], pad_value: int) -> torch.Tensor:
    max_len = max(v.shape[0] for v in vals)
    out = []
    for v in vals:
        if v.shape[0] < max_len:
            pad = torch.full((max_len - v.shape[0],), pad_value, dtype=v.dtype)
            v = torch.cat([v, pad])
        out.append(v)
    return torch.stack(out)
