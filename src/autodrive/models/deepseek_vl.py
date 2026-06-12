"""DeepSeek-VL 适配器骨架。

用户自行下载模型权重后，填好 load()/build_messages()/encode() 即可。
DeepSeek-VL2 的加载与 message 格式不同于 Qwen，注意：
- 通常用 `AutoModelForCausalLM` + DeepSeek 自带的 processor/VLChatProcessor
- 多图占位符与 chat template 不同
- LoRA target 视具体语言塔结构而定
"""

from __future__ import annotations

from typing import Any, Optional

from omegaconf import DictConfig

from autodrive.data.visual import VisualSample
from autodrive.models.base import MODELS, ModelAdapter


@MODELS.register("deepseek_vl")
class DeepSeekVLAdapter(ModelAdapter):
    name = "deepseek_vl"
    default_lora_targets = ["q_proj", "k_proj", "v_proj", "o_proj"]  # TODO: 核对
    assistant_marker = "<|Assistant|>"  # TODO: 核对 chat 模板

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
