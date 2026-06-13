"""ModelAdapter 抽象基类 —— 封装单个 VLM 的所有模型相关差异。

不同 VLM 在这些地方各不相同，全部收敛到 adapter 里：
- 模型类与 processor（Qwen2_5_VLForConditionalGeneration / AutoModel / ...）
- 多模态 message 的构造格式（chat content schema）
- chat template 与 vision-info 提取（各家有各自的官方 util）
- LoRA 的默认 target modules
- assistant 回复的起始 marker（assistant-only loss mask 定位用）
- 设备 / dtype / attention / 量化 的加载分支（含 CPU 回退，便于 Mac 冒烟）
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Optional

from omegaconf import DictConfig

from autodrive.data.visual import VisualSample
from autodrive.registry import Registry

MODELS: Registry["type[ModelAdapter]"] = Registry("models")


def get_adapter(name: str) -> "ModelAdapter":
    """按注册名实例化一个 adapter。"""
    return MODELS.get(name)()


class ModelAdapter(ABC):
    """单个 VLM 家族的适配器接口。"""

    #: 注册名，与 configs/models/*.yaml 的 `model.adapter` 对应
    name: str = "base"
    #: 该模型默认的 LoRA target modules（可被 config 覆盖）
    default_lora_targets: list[str] = []
    #: assistant 回复起始 token 串，用于把 prompt 部分 mask 成 -100
    assistant_marker: str = "<|im_start|>assistant"

    # ---- 加载 ----
    @abstractmethod
    def load(self, cfg: DictConfig) -> tuple[Any, Any]:
        """加载并返回 ``(model, processor)``。

        需处理：本地路径 vs HF id 解析、dtype（bf16/fp32）、device_map、
        attn_implementation、是否 4-bit 量化（QLoRA）、CPU 回退。
        """
        raise NotImplementedError

    # ---- 数据构造 ----
    @abstractmethod
    def build_messages(
        self,
        user_text: str,
        visual: VisualSample,
        assistant_text: Optional[str] = None,
    ) -> list[dict]:
        """把 (问题文本 + VisualSample[, 答案]) 组装成该模型的 chat messages。

        adapter 只决定"如何呈现"：把 visual 里的图片/时序帧转成该模型期望的 content
        （Qwen: image / video 项；视频原生模型走 frames）。"采哪些像素"已由 data/visual.py 决定。
        视频不支持的模型应降级为关键帧多图或明确报错。训练时传 assistant_text，推理时不传。
        """
        raise NotImplementedError

    @abstractmethod
    def process_vision_info(self, messages: list[dict]) -> Any:
        """从 messages 提取图像输入（调用该模型家族的官方 util）。"""
        raise NotImplementedError

    # ---- 编码（含 loss mask）----
    @abstractmethod
    def encode(
        self,
        processor: Any,
        messages: list[dict],
        max_length: int,
        for_training: bool = True,
    ) -> dict:
        """apply_chat_template + processor 编码，训练时构造 assistant-only 的 labels。"""
        raise NotImplementedError

    # ---- 通用工具 ----
    def mask_prompt_labels(self, input_ids, labels, tokenizer):
        """把 assistant_marker 之前的所有 label 置为 -100（只对回复算 loss）。

        默认实现可被子类复用（逻辑迁移自 legacy/train_q6.py 的 loss-mask 段）。
        """
        marker = tokenizer.encode(self.assistant_marker, add_special_tokens=False)
        ids = input_ids.tolist() if hasattr(input_ids, "tolist") else list(input_ids)
        for i in range(len(ids) - len(marker), -1, -1):
            if ids[i : i + len(marker)] == marker:
                labels[: i + len(marker)] = -100
                break
        return labels
