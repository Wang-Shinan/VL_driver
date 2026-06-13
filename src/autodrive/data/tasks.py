"""Task-specific cleaning."""

from __future__ import annotations

from autodrive.data.labels import extract_q6_label

ALL_TASKS = ["q1", "q2", "q3", "q4", "q5", "q5_front", "q6", "q6_simple", "q6_reason", "q7", "q8", "q9"]


def clean_task_data(data: list[dict], task: str) -> list[dict]:
    cleaned: list[dict] = []
    for item in data:
        convs = item.get("conversations") or []
        image = item.get("image") or ""
        if len(convs) < 2 or not image:
            continue
        user = convs[0].get("value", "")
        assistant = convs[1].get("value", "")
        out = {
            "id": item.get("id", ""),
            "conversations": [
                {"from": "human", "value": user},
                {"from": "gpt", "value": assistant},
            ],
            "image": image,
        }
        if task in ("q6", "q6_simple"):
            label = extract_q6_label(assistant)
            out["_label"] = label
            if task == "q6_simple":
                out["conversations"][1]["value"] = f"<SPEED PATH PLAN>{label}</SPEED PATH PLAN>"
        elif task == "q4":
            out["_label"] = assistant.strip()
        cleaned.append(out)
    return cleaned
