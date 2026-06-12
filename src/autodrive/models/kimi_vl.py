"""Kimi-VL 适配器骨架。

Kimi-VL（MoE 视觉语言模型）注意：
- 通常 `AutoModelForCausalLM` + 自带 processor，需 trust_remote_code=True
- MoE 结构，LoRA target 需核对（注意是否只挂在 attention/router 之外的专家层）
- chat 模板与图像占位与 Qwen 不同
"""

from __future__ import annotations

from typing import Any, Optional

from omegaconf import DictConfig

from autodrive.data.visual import VisualSample
from autodrive.models.base import MODELS, ModelAdapter


@MODELS.register("kimi_vl")
class KimiVLAdapter(ModelAdapter):
    name = "kimi_vl"
    default_lora_targets = ["q_proj", "k_proj", "v_proj", "o_proj"]  # TODO: 核对 MoE 结构
    assistant_marker = "<|im_assistant|>"  # TODO: 核对 chat 模板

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
