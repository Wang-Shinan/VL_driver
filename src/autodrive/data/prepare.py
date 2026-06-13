"""Prepare SuScape ShareGPT splits."""

from __future__ import annotations

import json
import os
import random
from collections import Counter
from pathlib import Path

from autodrive.data.labels import extract_q6_label, parse_q6_components
from autodrive.data.tasks import clean_task_data


def prepare(cfg) -> None:
    task = str(cfg.data.task)
    if task == "q6_reason":
        # 合并 q3(理由) + q6(决策)，同场景 id 对齐
        cleaned = build_q6_reason(Path(str(cfg.data.sharegpt_dir)).expanduser())
        total_raw = len(cleaned)
    elif task == "q6_cot_schema":
        # 合并 q3(理由) + q6(决策)，目标答案直接使用结构化 CoT JSON。
        cleaned = build_q6_cot_schema(Path(str(cfg.data.sharegpt_dir)).expanduser())
        total_raw = len(cleaned)
    else:
        qa_name = task.replace("_simple", "")
        src = Path(str(cfg.data.sharegpt_dir)).expanduser() / f"suscape_NQA_{qa_name}.json"
        if not src.exists():
            raise FileNotFoundError(f"找不到 QA 文件: {src}")
        data = json.loads(src.read_text(encoding="utf-8"))
        cleaned = clean_task_data(data, task)
        total_raw = len(data)
    if bool(cfg.data.get("fix_paths", True)):
        cleaned = fix_image_paths(cleaned, str(Path(str(cfg.data.scenes_dir)).expanduser()))
    train, val, test = split_data(cleaned, seed=int(cfg.seed))
    balance = str(cfg.data.get("balance", "none"))
    if balance != "none":
        train = balance_data(
            train,
            balance,
            int(cfg.seed),
            samples_per_label=cfg.data.get("samples_per_label"),
            min_samples_per_label=cfg.data.get("min_samples_per_label"),
        )
    out_dir = Path(str(cfg.data.data_root)).expanduser() / task
    out_dir.mkdir(parents=True, exist_ok=True)
    for split, rows in [("train", train), ("val", val), ("test", test)]:
        _save_sharegpt(rows, out_dir / f"{task}_{split}.json")
    stats = {
        "task": task,
        "total_raw": total_raw,
        "total_cleaned": len(cleaned),
        "train": len(train),
        "val": len(val),
        "test": len(test),
        "balance_strategy": balance,
        "label_distribution": dict(Counter(x.get("_label", "N/A") for x in cleaned)),
        "train_label_distribution": dict(Counter(x.get("_label", "N/A") for x in train)),
    }
    (out_dir / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DONE] 数据预处理完成: {out_dir}")


def build_q6_reason(sharegpt_dir: Path) -> list[dict]:
    """q6_reason 任务：把 q3 的自然语言理由拼到 q6 决策前，训练"先解释再决策"。

    q3 与 q6 共享场景 id（scene-XXXX_N_qK）。目标答案形如：
        <理由(来自 q3)>\\n<SPEED PATH PLAN>KEEP, STRAIGHT</SPEED PATH PLAN>
    结构化标签保留在**末尾**，评测时严格只取标签区，理由正文不会污染解析。
    """
    q6 = json.loads((sharegpt_dir / "suscape_NQA_q6.json").read_text(encoding="utf-8"))
    q3 = json.loads((sharegpt_dir / "suscape_NQA_q3.json").read_text(encoding="utf-8"))
    reason_by: dict[str, str] = {}
    for x in q3:
        base = str(x.get("id", "")).rsplit("_q3", 1)[0]
        convs = x.get("conversations") or []
        if base and len(convs) >= 2:
            reason_by[base] = (convs[1].get("value", "") or "").strip()

    cleaned: list[dict] = []
    for x in q6:
        convs = x.get("conversations") or []
        image = x.get("image") or ""
        if len(convs) < 2 or not image:
            continue
        base = str(x.get("id", "")).rsplit("_q6", 1)[0]
        label = extract_q6_label(convs[1].get("value", ""))
        reason = reason_by.get(base, "")
        tagged = f"<SPEED PATH PLAN>{label}</SPEED PATH PLAN>"
        answer = f"{reason}\n{tagged}" if reason else tagged
        user = convs[0].get("value", "").rstrip() + \
            "\nFirst briefly explain the key reason in one sentence, then give your decision."
        cleaned.append({
            "id": x.get("id", ""),
            "conversations": [
                {"from": "human", "value": user},
                {"from": "gpt", "value": answer},
            ],
            "image": image,
            "_label": label,  # 用于分层划分 / 均衡 / 评测对齐
        })
    return cleaned


def build_q6_cot_schema(sharegpt_dir: Path) -> list[dict]:
    """q6_cot_schema 任务：训练模型先组织驾驶证据，再用 JSON schema 输出 q6 决策。

    标注中的 q3 自由文本作为可用 reasoning seed；q6 标签仍是唯一评测目标。
    这样训练/推理都使用同一套 schema，评测时再归一化到 ``<SPEED PATH PLAN>``。
    """
    q6 = json.loads((sharegpt_dir / "suscape_NQA_q6.json").read_text(encoding="utf-8"))
    q3 = json.loads((sharegpt_dir / "suscape_NQA_q3.json").read_text(encoding="utf-8"))
    reason_by: dict[str, str] = {}
    for x in q3:
        base = str(x.get("id", "")).rsplit("_q3", 1)[0]
        convs = x.get("conversations") or []
        if base and len(convs) >= 2:
            reason_by[base] = (convs[1].get("value", "") or "").strip()

    cleaned: list[dict] = []
    for x in q6:
        convs = x.get("conversations") or []
        image = x.get("image") or ""
        if len(convs) < 2 or not image:
            continue
        base = str(x.get("id", "")).rsplit("_q6", 1)[0]
        label = extract_q6_label(convs[1].get("value", ""))
        speed, path = parse_q6_components(label)
        reason = reason_by.get(base, "")
        answer = {
            "objects": [],
            "road_layout": "Use the visible lane geometry, drivable area, and planned route.",
            "traffic_signals": "Use visible traffic lights, signs, crosswalks, and turn restrictions.",
            "temporal_evidence": reason,
            "risk_assessment": reason,
            "speed_decision": speed,
            "path_decision": path,
        }
        user = convs[0].get("value", "").rstrip() + (
            "\nInspect relevant objects, road/lane layout, traffic lights/signs, temporal motion, "
            "and safety risks. Return only valid JSON with fields: objects, road_layout, "
            "traffic_signals, temporal_evidence, risk_assessment, speed_decision, path_decision."
        )
        cleaned.append({
            "id": x.get("id", ""),
            "conversations": [
                {"from": "human", "value": user},
                {"from": "gpt", "value": json.dumps(answer, ensure_ascii=False)},
            ],
            "image": image,
            "_label": label,
        })
    return cleaned


def fix_image_paths(data: list[dict], scenes_dir: str) -> list[dict]:
    scenes = Path(scenes_dir).expanduser().resolve()
    for item in data:
        img = item.get("image", "")
        if "suscape_scenes/" in img:
            item["image"] = str(scenes / img.split("suscape_scenes/")[-1])
        elif img and not os.path.isabs(img):
            item["image"] = str(scenes / img)
    return data


def split_data(data: list[dict], train_ratio: float = 0.8, val_ratio: float = 0.1, seed: int = 42):
    rng = random.Random(seed)
    if any("_label" in x for x in data):
        groups: dict[str, list[dict]] = {}
        for item in data:
            groups.setdefault(item.get("_label", "unknown"), []).append(item)
        train: list[dict] = []
        val: list[dict] = []
        test: list[dict] = []
        for rows in groups.values():
            rng.shuffle(rows)
            n = len(rows)
            n_train = max(1, int(n * train_ratio)) if n else 0
            n_val = max(1, int(n * val_ratio)) if n - n_train > 1 else max(0, n - n_train)
            train.extend(rows[:n_train])
            val.extend(rows[n_train : n_train + n_val])
            test.extend(rows[n_train + n_val :])
        rng.shuffle(train)
        rng.shuffle(val)
        rng.shuffle(test)
        return train, val, test
    rows = list(data)
    rng.shuffle(rows)
    n = len(rows)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    return rows[:n_train], rows[n_train : n_train + n_val], rows[n_train + n_val :]


def balance_data(
    data: list[dict],
    strategy: str,
    seed: int,
    samples_per_label: int | None = None,
    min_samples_per_label: int | None = None,
) -> list[dict]:
    groups: dict[str, list[dict]] = {}
    for item in data:
        groups.setdefault(item.get("_label", "unknown"), []).append(item)
    if not groups:
        return data
    rng = random.Random(seed)
    if strategy == "upsample":
        target = max(len(v) for v in groups.values())
        out = [x for rows in groups.values() for x in rows + rng.choices(rows, k=target - len(rows))]
    elif strategy == "downsample":
        target = min(len(v) for v in groups.values())
        out = [x for rows in groups.values() for x in rng.sample(rows, target)]
    elif strategy == "balanced_subset":
        available = [len(rows) for rows in groups.values()]
        floor = int(min_samples_per_label or 1)
        eligible = {label: rows for label, rows in groups.items() if len(rows) >= floor}
        if not eligible:
            raise ValueError(
                f"balanced_subset 没有满足 min_samples_per_label={floor} 的标签组"
            )
        if samples_per_label is None:
            target = min(len(rows) for rows in eligible.values())
        else:
            target = int(samples_per_label)
        if target <= 0:
            raise ValueError("samples_per_label 必须为正整数")
        if target > min(available):
            print(
                "[WARN] balanced_subset target 超过最小标签组，"
                "较小标签会使用全部样本，较大标签下采样"
            )
        out = []
        for rows in eligible.values():
            k = min(target, len(rows))
            out.extend(rng.sample(rows, k))
    else:
        out = list(data)
    rng.shuffle(out)
    return out


def _save_sharegpt(data: list[dict], path: Path) -> None:
    rows = [{"id": x.get("id", ""), "conversations": x["conversations"], "image": x["image"]} for x in data]
    path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[INFO] 保存 {len(rows)} 条: {path}")
