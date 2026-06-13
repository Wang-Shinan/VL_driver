"""Gemma 4 E4B multimodal adapter.

The historical config name is kept as ``gemma3n`` for compatibility with the
initial scaffold, but the downloaded model is Gemma 4 E4B.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from omegaconf import DictConfig

from autodrive.data.visual import VisualSample
from autodrive.models.base import MODELS, ModelAdapter


@MODELS.register("gemma3n")
class Gemma3nAdapter(ModelAdapter):
    name = "gemma3n"
    # Gemma 4 wraps attention projections in Gemma4ClippableLinear; PEFT LoRA
    # must target the underlying torch.nn.Linear child.
    default_lora_targets = ["q_proj.linear", "k_proj.linear", "v_proj.linear", "o_proj.linear"]
    assistant_marker = "<|turn>model"

    def load(self, cfg: DictConfig) -> tuple[Any, Any]:
        import torch
        from transformers import AutoModelForMultimodalLM, AutoProcessor

        model_path = str(Path(str(cfg.model.path)).expanduser())
        has_cuda = torch.cuda.is_available()
        dtype_name = str(cfg.model.get("dtype", "bf16")).lower()
        dtype = "auto"
        if has_cuda and dtype_name in ("bf16", "bfloat16"):
            dtype = torch.bfloat16
        elif has_cuda and dtype_name in ("fp16", "float16"):
            dtype = torch.float16
        elif not has_cuda:
            dtype = torch.float32

        processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
        kwargs = {"device_map": cfg.model.get("device_map", "auto") if has_cuda else None, "trust_remote_code": True}
        attn_impl = cfg.model.get("attn_impl")
        if attn_impl:
            kwargs["attn_implementation"] = str(attn_impl)
        try:
            model = AutoModelForMultimodalLM.from_pretrained(model_path, dtype=dtype, **kwargs)
        except TypeError:
            kwargs.pop("attn_implementation", None)
            model = AutoModelForMultimodalLM.from_pretrained(model_path, torch_dtype=dtype, **kwargs)
        if not has_cuda:
            model.to("cpu")
        return model, processor

    def build_messages(
        self, user_text: str, visual: VisualSample, assistant_text: Optional[str] = None
    ) -> list[dict]:
        content: list[dict] = []
        images = list(visual.images)
        if visual.frames:
            images.extend(visual.frames)
        parts = user_text.split("<image>")
        img_idx = 0
        for i, part in enumerate(parts):
            if i > 0 and img_idx < len(images):
                content.append({"type": "image", "url": _local_image_path(images[img_idx])})
                img_idx += 1
            if part.strip():
                content.append({"type": "text", "text": part.strip()})
        for image in images[img_idx:]:
            content.insert(0, {"type": "image", "url": _local_image_path(image)})
        messages = [{"role": "user", "content": content}]
        if assistant_text is not None:
            messages.append({"role": "assistant", "content": [{"type": "text", "text": assistant_text}]})
        return messages

    def process_vision_info(self, messages: list[dict]) -> Any:
        return None, None

    def encode(
        self, processor: Any, messages: list[dict], max_length: int, for_training: bool = True
    ) -> dict:
        inputs = self.prepare_generation_inputs(processor, messages, None, for_training=for_training)
        inputs = {k: v.squeeze(0) for k, v in inputs.items()}
        if for_training:
            labels = inputs["input_ids"].clone()
            pad_id = processor.tokenizer.pad_token_id
            if pad_id is not None:
                labels[labels == pad_id] = -100
            inputs["labels"] = self.mask_prompt_labels(inputs["input_ids"], labels, processor.tokenizer)
        return inputs

    def prepare_generation_inputs(self, processor: Any, messages: list[dict], model: Any, for_training: bool = False):
        kwargs = {
            "tokenize": True,
            "return_dict": True,
            "return_tensors": "pt",
            "add_generation_prompt": not for_training,
        }
        try:
            inputs = processor.apply_chat_template(messages, enable_thinking=False, **kwargs)
        except TypeError:
            inputs = processor.apply_chat_template(messages, **kwargs)
        if model is not None:
            inputs = inputs.to(model.device)
        return inputs

    def decode_generation(self, processor: Any, output_ids, input_len: int) -> str:
        response = processor.decode(output_ids[0][input_len:], skip_special_tokens=False)
        if hasattr(processor, "parse_response"):
            try:
                parsed = processor.parse_response(response)
                if isinstance(parsed, dict):
                    return str(parsed.get("content", "")).strip()
                return str(parsed).strip()
            except Exception:
                pass
        return response.strip()


def _local_image_path(path: str) -> str:
    p = Path(path).expanduser()
    return str(p if p.is_absolute() else Path.cwd().joinpath(p))
