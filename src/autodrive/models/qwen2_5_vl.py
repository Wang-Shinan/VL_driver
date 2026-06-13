"""Qwen2.5-VL 适配器 —— 由 legacy/train_q6.py 与 legacy/inference.py 提炼。

这是当前唯一已跑通的模型，作为 ModelAdapter 接口的参考实现。
迁移要点（来自 legacy/train_q6.py）：
- 多视角图片加载（6 相机，front/front_right/.../rear_right），单图自动 pad
- assistant-only loss mask（用 `<|im_start|>assistant` 定位）
- 本地路径优先 + HF 缓存 snapshot_download 回退
- eager attention（RTX 5090 跳过 flash-attn）
- 用官方 `qwen_vl_utils.process_vision_info`（替代 legacy 手写 bytes 版）
"""

from __future__ import annotations

from typing import Any, Optional
from pathlib import Path

from omegaconf import DictConfig

from autodrive.data.visual import VisualSample
from autodrive.models.base import MODELS, ModelAdapter


@MODELS.register("qwen2_5_vl")
class Qwen25VLAdapter(ModelAdapter):
    name = "qwen2_5_vl"
    default_lora_targets = [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ]
    assistant_marker = "<|im_start|>assistant"

    def load(self, cfg: DictConfig) -> tuple[Any, Any]:
        import os
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        from autodrive.peft_methods import quantization_config_for

        os.environ.setdefault("HF_HUB_DISABLE_STRICT_VALIDATION", "1")
        os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")

        model_path = str(cfg.model.path)
        resolved = str(Path(model_path).expanduser()) if Path(model_path).expanduser().is_dir() else model_path
        if not Path(resolved).is_dir():
            try:
                from huggingface_hub import snapshot_download

                resolved = snapshot_download(model_path, local_files_only=True)
            except Exception:
                resolved = model_path

        has_cuda = torch.cuda.is_available()
        dtype_name = str(cfg.model.get("dtype", "bf16")).lower()
        dtype = torch.float32
        if has_cuda and dtype_name in ("bf16", "bfloat16"):
            dtype = torch.bfloat16
        elif has_cuda and dtype_name in ("fp16", "float16"):
            dtype = torch.float16

        processor = AutoProcessor.from_pretrained(
            resolved,
            min_pixels=int(cfg.model.get("min_pixels", cfg.model.max_pixels // 4)),
            max_pixels=int(cfg.model.max_pixels),
            trust_remote_code=True,
        )
        load_kwargs = {
            "torch_dtype": dtype,
            "attn_implementation": str(cfg.model.get("attn_impl", "eager")),
            "trust_remote_code": True,
        }
        if has_cuda:
            load_kwargs["device_map"] = cfg.model.get("device_map", "auto")
        qcfg = quantization_config_for(cfg)
        if qcfg is not None:
            load_kwargs["quantization_config"] = qcfg
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(resolved, **load_kwargs)
        if not has_cuda:
            model.to("cpu")
        return model, processor

    def build_messages(
        self, user_text: str, visual: VisualSample, assistant_text: Optional[str] = None
    ) -> list[dict]:
        content: list[Any] = []
        parts = user_text.split("<image>")
        img_idx = 0
        for i, part in enumerate(parts):
            if part.strip():
                content.append({"type": "text", "text": part.strip()})
            if i < len(parts) - 1:
                if img_idx < len(visual.images):
                    content.append({"type": "image", "image": visual.images[img_idx]})
                    img_idx += 1
        for image in visual.images[img_idx:]:
            content.append({"type": "image", "image": image})
        if visual.frames:
            content.append({"type": "video", "video": visual.frames, "fps": visual.fps})
        messages = [{"role": "user", "content": content}]
        if assistant_text is not None:
            messages.append({"role": "assistant", "content": assistant_text})
        return messages

    def process_vision_info(self, messages: list[dict]) -> Any:
        from qwen_vl_utils import process_vision_info

        return process_vision_info(messages)

    def encode(
        self, processor: Any, messages: list[dict], max_length: int, for_training: bool = True
    ) -> dict:
        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=not for_training
        )
        image_inputs, video_inputs = self.process_vision_info(messages)
        inputs = processor(
            text=[text],
            images=image_inputs or None,
            videos=video_inputs or None,
            padding=True,
            return_tensors="pt",
        )
        vision_keys = {"pixel_values", "image_grid_thw", "pixel_values_videos", "video_grid_thw"}
        inputs = {k: (v if k in vision_keys else v.squeeze(0)) for k, v in inputs.items()}
        if for_training:
            labels = inputs["input_ids"].clone()
            pad_id = processor.tokenizer.pad_token_id
            if pad_id is not None:
                labels[labels == pad_id] = -100
            inputs["labels"] = self.mask_prompt_labels(inputs["input_ids"], labels, processor.tokenizer)
        return inputs
