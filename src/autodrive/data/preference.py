"""Preference data construction for q6 RLHF-style tuning.

The preference signal is derived offline from q7 future trajectories. The
trajectory is never added to the model input; it is only used to filter q6
samples whose official label is supported by how the car actually moved.
"""

from __future__ import annotations

import json
import math
import os
import random
import re
from pathlib import Path

from autodrive.data.labels import extract_q6_label, parse_q6_components
from autodrive.data.prepare import balance_data, fix_image_paths, split_data

Q6_LABELS = [
    "KEEP, STRAIGHT",
    "KEEP, RIGHT_TURN",
    "KEEP, LEFT_TURN",
    "DECELERATE, STRAIGHT",
    "DECELERATE, RIGHT_TURN",
    "DECELERATE, LEFT_TURN",
    "STOP, STRAIGHT",
    "ACCELERATE, STRAIGHT",
    "KEEP, RIGHT_CHANGE",
    "KEEP, LEFT_CHANGE",
]

_POINT_RE = re.compile(r"\[(-?\d+(?:\.\d+)?),\s*(-?\d+(?:\.\d+)?)\]")


def build_q6_pref(cfg) -> Path:
    """Build train/val/test q6 preference pairs and return the train path."""
    sharegpt_dir = Path(str(cfg.data.sharegpt_dir)).expanduser()
    q6_path = sharegpt_dir / "suscape_NQA_q6.json"
    q7_path = sharegpt_dir / "suscape_NQA_q7.json"
    if not q6_path.exists() or not q7_path.exists():
        raise FileNotFoundError(f"需要 q6/q7 QA 文件: {q6_path}, {q7_path}")

    q6_rows = json.loads(q6_path.read_text(encoding="utf-8"))
    q7_rows = json.loads(q7_path.read_text(encoding="utf-8"))
    q7_by_base: dict[str, dict] = {}
    for item in q7_rows:
        base = str(item.get("id", "")).rsplit("_q7", 1)[0]
        if base:
            q7_by_base[base] = item

    rng = random.Random(int(cfg.seed))
    rows: list[dict] = []
    for item in q6_rows:
        convs = item.get("conversations") or []
        image = item.get("image") or ""
        if len(convs) < 2 or not image:
            continue
        base = str(item.get("id", "")).rsplit("_q6", 1)[0]
        q7 = q7_by_base.get(base)
        if not q7:
            continue
        chosen = extract_q6_label(convs[1].get("value", ""))
        derived = outcome_from_q7(q7, convs[0].get("value", ""))
        if derived != chosen:
            continue
        rejected = _rejected_for(chosen, rng)
        prompt = _q6_prompt_for_pref(convs[0].get("value", ""))
        rows.append({
            "id": item.get("id", ""),
            "prompt": prompt,
            "chosen": f"<SPEED PATH PLAN>{chosen}</SPEED PATH PLAN>",
            "rejected": f"<SPEED PATH PLAN>{rejected}</SPEED PATH PLAN>",
            "image": image,
            "_label": chosen,
            "_q7_outcome": derived,
        })

    if bool(cfg.data.get("fix_paths", True)):
        rows = fix_image_paths(rows, str(Path(str(cfg.data.scenes_dir)).expanduser()))

    balance = str(cfg.data.get("balance", "none"))
    if balance != "none":
        rows = balance_data(
            rows,
            balance,
            int(cfg.seed),
            samples_per_label=cfg.data.get("samples_per_label"),
            min_samples_per_label=cfg.data.get("min_samples_per_label"),
        )

    max_pairs = cfg.train.get("max_preference_pairs", None) if "train" in cfg else None
    if max_pairs:
        rng.shuffle(rows)
        rows = rows[: int(max_pairs)]

    train, val, test = split_data(rows, seed=int(cfg.seed))
    out_dir = Path(str(cfg.data.data_root)).expanduser() / "q6_pref"
    out_dir.mkdir(parents=True, exist_ok=True)
    for split, split_rows in [("train", train), ("val", val), ("test", test)]:
        _save_pref(split_rows, out_dir / f"q6_pref_{split}.json")
    stats = {
        "total_pairs": len(rows),
        "train": len(train),
        "val": len(val),
        "test": len(test),
        "balance_strategy": balance,
    }
    (out_dir / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_dir / "q6_pref_train.json"


def outcome_from_q7(q7_item: dict, q6_prompt: str) -> str:
    convs = q7_item.get("conversations") or []
    text = convs[1].get("value", "") if len(convs) >= 2 else ""
    points = [(float(x), float(y)) for x, y in _POINT_RE.findall(text)]
    if len(points) < 2:
        return "KEEP, STRAIGHT"

    current_speed = _current_speed(q6_prompt)
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    total_x = xs[-1] - xs[0]
    if total_x < 2.0:
        speed = "STOP"
    else:
        v_early = _segment_speed(points[: min(3, len(points))])
        v_late = _segment_speed(points[-min(3, len(points)) :])
        baseline = current_speed if current_speed > 0.1 else max(v_early, 0.1)
        if v_late < 0.6 * baseline:
            speed = "DECELERATE"
        elif v_late > 1.5 * baseline and v_late > v_early * 1.2:
            speed = "ACCELERATE"
        else:
            speed = "KEEP"

    dy = ys[-1] - ys[0]
    dx = max(abs(xs[-1] - xs[0]), 1e-6)
    heading = math.degrees(math.atan2(abs(dy), dx))
    if abs(dy) < 1.2 and heading < 10:
        path = "STRAIGHT"
    elif heading > 15:
        path = "LEFT_TURN" if dy > 0 else "RIGHT_TURN"
    elif abs(dy) >= 1.2:
        path = "LEFT_CHANGE" if dy > 0 else "RIGHT_CHANGE"
    else:
        path = "STRAIGHT"
    return f"{speed}, {path}"


def _segment_speed(points: list[tuple[float, float]]) -> float:
    if len(points) < 2:
        return 0.0
    return max(0.0, (points[-1][0] - points[0][0]) / (0.5 * (len(points) - 1)))


def _current_speed(prompt: str) -> float:
    match = re.search(r"current speed is\s*([0-9.]+)", prompt or "", flags=re.IGNORECASE)
    if not match:
        return 0.0
    try:
        return float(match.group(1))
    except ValueError:
        return 0.0


def _rejected_for(chosen: str, rng: random.Random) -> str:
    if chosen != "KEEP, STRAIGHT":
        return "KEEP, STRAIGHT"
    minority = [label for label in Q6_LABELS if label != chosen]
    return rng.choice(minority)


def _q6_prompt_for_pref(original: str) -> str:
    return (
        (original or "").rstrip()
        + "\nPredict the driving plan for the next three seconds. "
        "Answer exactly as <SPEED PATH PLAN>SPEED, PATH</SPEED PATH PLAN>."
    )


def _save_pref(rows: list[dict], path: Path) -> None:
    clean = [
        {
            "id": x.get("id", ""),
            "prompt": x["prompt"],
            "chosen": x["chosen"],
            "rejected": x["rejected"],
            "image": x["image"],
            "_label": x.get("_label", ""),
            "_q7_outcome": x.get("_q7_outcome", ""),
        }
        for x in rows
        if os.path.exists(str(x.get("image", "")))
    ]
    path.write_text(json.dumps(clean, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[INFO] 保存偏好对 {len(clean)} 条: {path}")
