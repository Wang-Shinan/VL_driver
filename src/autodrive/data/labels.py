"""Single source of truth for task labels.

两种解析模式：
- 宽容（strict=False，默认）：匹配不到就兜底 KEEP/STRAIGHT。仅用于**清洗标注答案(GT)**，
  因为 GT 永远是规范的自然语言，不会真的匹配失败。
- 严格（strict=True）：匹配不到记 ``UNPARSED``，不兜底。用于**评估模型预测**——
  这样占位词复读("SPEED, PATH")、乱码、空输出会被如实计为解析失败，而不是被悄悄
  算成多数类 KEEP/STRAIGHT 拉高准确率。

另外：当输出里带有 ``<SPEED PATH PLAN>...</SPEED PATH PLAN>`` 标签时，**只解析标签区内**，
避免带推理(q6_reason / CoT)时，理由正文里的 "decelerating/turn left" 等词污染解析。
"""

from __future__ import annotations

SPEED_LABELS = ["KEEP", "ACCELERATE", "DECELERATE", "STOP"]
PATH_LABELS = ["STRAIGHT", "RIGHT_TURN", "LEFT_TURN", "RIGHT_CHANGE", "LEFT_CHANGE"]
UNPARSED = "UNPARSED"

_SPEED_MAP = {
    "maintain the current speed": "KEEP",
    "maintain current speed": "KEEP",
    "maintain speed": "KEEP",
    "keep": "KEEP",
    "accelerate": "ACCELERATE",
    "decelerate": "DECELERATE",
    "slow": "DECELERATE",
    "stop the car": "STOP",
    "stop": "STOP",
}
_PATH_MAP = {
    "change to the right lane": "RIGHT_CHANGE",
    "change right": "RIGHT_CHANGE",
    "right change": "RIGHT_CHANGE",
    "change to the left lane": "LEFT_CHANGE",
    "change left": "LEFT_CHANGE",
    "left change": "LEFT_CHANGE",
    "turn right": "RIGHT_TURN",
    "right turn": "RIGHT_TURN",
    "turn left": "LEFT_TURN",
    "left turn": "LEFT_TURN",
    "go straight": "STRAIGHT",
    "straight": "STRAIGHT",
}

_OPEN = "<speed path plan>"
_CLOSE = "</speed path plan>"


def extract_q6_label(text: str, strict: bool = False) -> str:
    """取出 ``"<SPEED>, <PATH>"``。有标签时只看标签区内（防理由正文污染）。"""
    text = (text or "").strip()
    lower = text.lower()
    start = lower.find(_OPEN)
    if start >= 0:
        end = lower.find(_CLOSE, start)
        content = text[start + len(_OPEN): end if end >= 0 else None]
        return normalize_q6_label(content, strict=strict)
    return normalize_q6_label(text, strict=strict)


def normalize_q6_label(label: str, strict: bool = False) -> str:
    """关键词匹配规范化。strict=True 时匹配不到记 UNPARSED，不兜底多数类。"""
    label = (label or "").strip().lower().replace("_", " ")
    speed = next((v for k, v in _SPEED_MAP.items() if k in label), None)
    path = next((v for k, v in _PATH_MAP.items() if k in label), None)
    if strict:
        speed = speed if speed is not None else UNPARSED
        path = path if path is not None else UNPARSED
    else:
        speed = speed if speed is not None else "KEEP"
        path = path if path is not None else "STRAIGHT"
    return f"{speed}, {path}"


def parse_q6_components(label: str) -> tuple[str, str]:
    parts = [p.strip() for p in (label or "").split(",")]
    if len(parts) >= 2:
        return parts[0], parts[1]
    return UNPARSED, UNPARSED
