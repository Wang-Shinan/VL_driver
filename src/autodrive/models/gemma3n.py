"""Gemma 3n (E4B) 适配器骨架。

Gemma 3n 是多模态模型，注意：
- 用 `AutoProcessor` + `Gemma3nForConditionalGeneration`（或对应类）
- chat 模板与图像占位与 Qwen 不同（<start_of_turn>model 等）
- E4B 为有效 4B 参数的 MatFormer 变体，显存友好
"""

from __future__ import annotations

from typing import Any, Optional

from omegaconf import DictConfig

from autodrive.data.visual import VisualSample
from autodrive.models.base import MODELS, ModelAdapter


@MODELS.register("gemma3n")
class Gemma3nAdapter(ModelAdapter):
    name = "gemma3n"
    default_lora_targets = ["q_proj", "k_proj", "v_proj", "o_proj"]  # TODO: 核对
    assistant_marker = "<start_of_turn>model"  # TODO: 核对 chat 模板

    def load(self, cfg: DictConfig) -> tuple[Any, Any]:
        raise NotImplementedError("TODO(P6): 用户下载模型后填写")

    def build_messages(
        self, user_text: str, visual: VisualSample, assistant_text: Optional[str] = None
    ) -> list[dict]:
        raise NotImplementedError("TODO(P6)")

    def process_vision_info(self, messages: list[dict]) -> Any:
        raise NotImplementedError("TODO(P6)")

    def encode(
        self, processor: Any, messages: list[dict], max_length: int, for_training: bool = True
    ) -> dict:
        raise NotImplementedError("TODO(P6)")
