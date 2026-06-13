"""Prepare SuScape ShareGPT splits."""

from __future__ import annotations

import json
import os
import random
from collections import Counter
from pathlib import Path

from autodrive.data.tasks import clean_task_data


def prepare(cfg) -> None:
    task = str(cfg.data.task)
    qa_name = task.replace("_simple", "")
    src = Path(str(cfg.data.sharegpt_dir)).expanduser() / f"suscape_NQA_{qa_name}.json"
    if not src.exists():
        raise FileNotFoundError(f"找不到 QA 文件: {src}")
    data = json.loads(src.read_text(encoding="utf-8"))
    cleaned = clean_task_data(data, task)
    if bool(cfg.data.get("fix_paths", True)):
        cleaned = fix_image_paths(cleaned, str(Path(str(cfg.data.scenes_dir)).expanduser()))
    train, val, test = split_data(cleaned, seed=int(cfg.seed))
    balance = str(cfg.data.get("balance", "none"))
    if balance != "none":
        train = balance_data(train, balance, int(cfg.seed))
    out_dir = Path(str(cfg.data.data_root)).expanduser() / task
    out_dir.mkdir(parents=True, exist_ok=True)
    for split, rows in [("train", train), ("val", val), ("test", test)]:
        _save_sharegpt(rows, out_dir / f"{task}_{split}.json")
    stats = {
        "task": task,
        "total_raw": len(data),
        "total_cleaned": len(cleaned),
        "train": len(train),
        "val": len(val),
        "test": len(test),
        "balance_strategy": balance,
        "label_distribution": dict(Counter(x.get("_label", "N/A") for x in cleaned)),
    }
    (out_dir / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DONE] 数据预处理完成: {out_dir}")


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


def balance_data(data: list[dict], strategy: str, seed: int) -> list[dict]:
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
    else:
        out = list(data)
    rng.shuffle(out)
    return out


def _save_sharegpt(data: list[dict], path: Path) -> None:
    rows = [{"id": x.get("id", ""), "conversations": x["conversations"], "image": x["image"]} for x in data]
    path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[INFO] 保存 {len(rows)} 条: {path}")
