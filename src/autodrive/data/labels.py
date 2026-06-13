"""Single source of truth for task labels."""

from __future__ import annotations

SPEED_LABELS = ["KEEP", "ACCELERATE", "DECELERATE", "STOP"]
PATH_LABELS = ["STRAIGHT", "RIGHT_TURN", "LEFT_TURN", "RIGHT_CHANGE", "LEFT_CHANGE"]


def extract_q6_label(text: str) -> str:
    text = (text or "").strip()
    lower = text.lower()
    start = lower.find("<speed path plan>")
    if start >= 0:
        end = lower.find("</speed path plan>", start)
        content = text[start + len("<SPEED PATH PLAN>") : end if end >= 0 else None]
        return normalize_q6_label(content)
    return normalize_q6_label(text)


def normalize_q6_label(label: str) -> str:
    label = (label or "").strip().lower().replace("_", " ")
    speed = "KEEP"
    path = "STRAIGHT"
    speed_map = {
        "maintain the current speed": "KEEP",
        "keep": "KEEP",
        "accelerate": "ACCELERATE",
        "decelerate": "DECELERATE",
        "slow": "DECELERATE",
        "stop the car": "STOP",
        "stop": "STOP",
    }
    path_map = {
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
    for key, value in speed_map.items():
        if key in label:
            speed = value
            break
    for key, value in path_map.items():
        if key in label:
            path = value
            break
    return f"{speed}, {path}"


def parse_q6_components(label: str) -> tuple[str, str]:
    parts = [p.strip() for p in (label or "").split(",")]
    if len(parts) >= 2:
        return parts[0], parts[1]
    return "UNKNOWN", "UNKNOWN"
