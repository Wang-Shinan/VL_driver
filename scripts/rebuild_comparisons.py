#!/usr/bin/env python3
"""Rebuild eval metrics and comparison plots from experiment manifests."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from autodrive.eval.metrics import compare_models, evaluate_generic, evaluate_q6


def rebuild_experiment(exp_dir: Path) -> None:
    manifest_path = exp_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"missing manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    eval_dirs: list[str] = []
    labels: list[str] = []
    for row in manifest.get("runs", []):
        if row.get("status") != "complete":
            continue
        pred = Path(row["predictions"])
        eval_dir = Path(row["eval_dir"])
        task = row.get("task", "q6")
        if not pred.exists():
            print(f"[SKIP] missing predictions: {pred}")
            continue
        if task in ("q6", "q6_simple", "q6_reason", "q6_cot_schema"):
            evaluate_q6(str(pred), str(eval_dir))
        else:
            evaluate_generic(str(pred), str(eval_dir))
        eval_dirs.append(str(eval_dir))
        labels.append(row["name"])
    if eval_dirs:
        compare_models(eval_dirs, labels, str(exp_dir / "comparison"))
        print(f"[DONE] rebuilt {exp_dir}")
    else:
        print(f"[WARN] no complete runs with predictions: {exp_dir}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+", help="Experiment directories or a root containing experiments")
    args = parser.parse_args()
    for raw in args.paths:
        path = Path(raw).expanduser()
        if (path / "manifest.json").exists():
            rebuild_experiment(path)
        else:
            for manifest in sorted(path.glob("*/manifest.json")):
                rebuild_experiment(manifest.parent)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
