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
        # TODO(P1): 迁移 legacy/train_q6.py::train 的加载段
        #   - 解析 cfg.model.path（本地目录 / HF id / 缓存）
        #   - AutoProcessor.from_pretrained(max_pixels=...)
        #   - Qwen2_5_VLForConditionalGeneration.from_pretrained(
        #       dtype, device_map, attn_implementation, [quantization_config])
        #   - CPU 回退：无 CUDA 时 device_map=None, dtype=float32
        raise NotImplementedError("TODO(P1)")

    def build_messages(
        self, user_text: str, visual: VisualSample, assistant_text: Optional[str] = None
    ) -> list[dict]:
        # TODO(P1): visual.images -> {"type":"image","image":path}
        #           visual.frames -> {"type":"video","video":[帧...], "fps":visual.fps}
        #           （Qwen 的 process_vision_info 原生支持 image / video 两种）
        raise NotImplementedError("TODO(P1)")

    def process_vision_info(self, messages: list[dict]) -> Any:
        # TODO(P1): from qwen_vl_utils import process_vision_info
        raise NotImplementedError("TODO(P1)")

    def encode(
        self, processor: Any, messages: list[dict], max_length: int, for_training: bool = True
    ) -> dict:
        # TODO(P1): 迁移 legacy/train_q6.py::__getitem__ 的编码 + loss-mask 段
        raise NotImplementedError("TODO(P1)")
