#!/usr/bin/env python3
"""Summarize experiment manifests and metrics into redraw-friendly tables."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf


FIELDS = [
    "experiment",
    "run",
    "status",
    "task",
    "model_adapter",
    "model_path",
    "vision_mode",
    "use_text",
    "balance",
    "samples_per_label",
    "min_samples_per_label",
    "peft_method",
    "peft_rank",
    "peft_alpha",
    "train_max_steps",
    "infer_max_samples",
    "total_samples",
    "parse_errors",
    "parse_failure_rate",
    "unparsed_speed",
    "unparsed_path",
    "joint_accuracy",
    "speed_accuracy",
    "path_accuracy",
    "speed_macro_f1",
    "path_macro_f1",
    "speed_recall_keep",
    "speed_recall_accelerate",
    "speed_recall_decelerate",
    "speed_recall_stop",
    "path_recall_straight",
    "path_recall_right_turn",
    "path_recall_left_turn",
    "path_recall_right_change",
    "path_recall_left_change",
    "predictions",
    "metrics",
    "comparison_json",
    "comparison_png",
]


def _get(cfg: Any, path: str, default: Any = "") -> Any:
    cur = cfg
    for part in path.split("."):
        if cur is None:
            return default
        try:
            if part not in cur:
                return default
            cur = cur[part]
        except TypeError:
            return default
    return cur


def _load_cfg(path: str | None) -> Any:
    if not path:
        return {}
    cfg_path = Path(path).expanduser()
    if not cfg_path.exists():
        return {}
    return OmegaConf.load(cfg_path)


def _load_json(path: str | None) -> dict[str, Any]:
    if not path:
        return {}
    json_path = Path(path).expanduser()
    if not json_path.exists():
        return {}
    return json.loads(json_path.read_text(encoding="utf-8"))


def summarize_experiment(exp_dir: Path) -> list[dict[str, Any]]:
    manifest_path = exp_dir / "manifest.json"
    if not manifest_path.exists():
        return []
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    comparison_dir = exp_dir / "comparison"
    rows: list[dict[str, Any]] = []
    for run in manifest.get("runs", []):
        cfg = _load_cfg(run.get("resolved_config"))
        metrics = _load_json(run.get("metrics"))
        row = {
            "experiment": manifest.get("experiment", exp_dir.name),
            "run": run.get("name", ""),
            "status": run.get("status", ""),
            "task": run.get("task", _get(cfg, "data.task")),
            "model_adapter": run.get("model_adapter", _get(cfg, "model.adapter")),
            "model_path": run.get("model_path", _get(cfg, "model.path")),
            "vision_mode": _get(cfg, "data.vision.mode"),
            "use_text": _get(cfg, "data.use_text", True),
            "balance": _get(cfg, "data.balance"),
            "samples_per_label": _get(cfg, "data.samples_per_label"),
            "min_samples_per_label": _get(cfg, "data.min_samples_per_label"),
            "peft_method": _get(cfg, "peft.method"),
            "peft_rank": _get(cfg, "peft.rank"),
            "peft_alpha": _get(cfg, "peft.alpha"),
            "train_max_steps": _get(cfg, "train.max_steps", -1),
            "infer_max_samples": _get(cfg, "infer.max_samples", ""),
            "total_samples": metrics.get("total_samples", ""),
            "parse_errors": metrics.get("parse_errors", ""),
            "parse_failure_rate": metrics.get("parse_failure_rate", ""),
            "unparsed_speed": metrics.get("unparsed_speed", ""),
            "unparsed_path": metrics.get("unparsed_path", ""),
            "joint_accuracy": metrics.get("joint_accuracy", ""),
            "speed_accuracy": metrics.get("speed_accuracy", ""),
            "path_accuracy": metrics.get("path_accuracy", ""),
            "speed_macro_f1": metrics.get("speed_macro_f1", ""),
            "path_macro_f1": metrics.get("path_macro_f1", ""),
            "speed_recall_keep": metrics.get("speed_recall_keep", ""),
            "speed_recall_accelerate": metrics.get("speed_recall_accelerate", ""),
            "speed_recall_decelerate": metrics.get("speed_recall_decelerate", ""),
            "speed_recall_stop": metrics.get("speed_recall_stop", ""),
            "path_recall_straight": metrics.get("path_recall_straight", ""),
            "path_recall_right_turn": metrics.get("path_recall_right_turn", ""),
            "path_recall_left_turn": metrics.get("path_recall_left_turn", ""),
            "path_recall_right_change": metrics.get("path_recall_right_change", ""),
            "path_recall_left_change": metrics.get("path_recall_left_change", ""),
            "predictions": run.get("predictions", ""),
            "metrics": run.get("metrics", ""),
            "comparison_json": str(comparison_dir / "comparison.json"),
            "comparison_png": str(comparison_dir / "comparison.png"),
        }
        rows.append(row)
    return rows


def write_outputs(rows: list[dict[str, Any]], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in FIELDS})
    json_path = output.with_suffix(".json")
    json_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DONE] wrote {len(rows)} rows -> {output}")
    print(f"[DONE] wrote {len(rows)} rows -> {json_path}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="/root/autodl-fs/VL_driver/output/experiments")
    parser.add_argument("--experiments", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    root = Path(args.root).expanduser()
    rows: list[dict[str, Any]] = []
    for name in args.experiments:
        exp_dir = Path(name).expanduser()
        if not exp_dir.is_absolute():
            exp_dir = root / name
        exp_rows = summarize_experiment(exp_dir)
        if not exp_rows:
            print(f"[WARN] no manifest rows: {exp_dir}")
        rows.extend(exp_rows)
    write_outputs(rows, Path(args.output).expanduser())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
