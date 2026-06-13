"""对比实验运行器 —— 迁移自 legacy/run_experiments.py，改为配置驱动。

一个实验组 = 一组 (model × peft × algo) 配置；逐个跑 prepare→train→infer→eval，
最后汇总 compare。实验定义从 configs/experiments/*.yaml 读取，而非硬编码 dict。
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from omegaconf import DictConfig
from omegaconf import OmegaConf

from autodrive.config import CONFIG_ROOT


def _load_default(name: str):
    path = CONFIG_ROOT / (f"{name}.yaml" if not name.endswith(".yaml") else name)
    if not path.exists():
        raise FileNotFoundError(f"实验默认配置不存在: {path}")
    return OmegaConf.load(path)


def _task_file(cfg: DictConfig, split: str) -> Path:
    task = str(cfg.data.task)
    return Path(str(cfg.data.data_root)).expanduser() / task / f"{task}_{split}.json"


def _model_available(cfg: DictConfig) -> bool:
    path = Path(str(cfg.model.path)).expanduser()
    if not path.exists():
        return False
    if any(path.glob("*.safetensors")) or any(path.glob("pytorch_model*.bin")):
        return True
    if (path / "model.safetensors.index.json").exists() or (path / "pytorch_model.bin.index.json").exists():
        return True
    # Some interrupted downloaders leave shards under hidden temp directories; do not treat those as ready.
    return False


def _snapshot_run(run_cfg: DictConfig, run_dir: Path) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(run_cfg, run_dir / "resolved_config.yaml")


def _write_manifest(output_root: Path, exp_name: str, rows: list[dict]) -> None:
    manifest = {
        "experiment": exp_name,
        "runs": rows,
    }
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def run_experiment(cfg: DictConfig) -> None:
    """Run a configured experiment group sequentially."""
    from autodrive.data.prepare import prepare
    from autodrive.eval.metrics import compare_models, evaluate_q6, evaluate_generic
    from autodrive.inference import run_inference
    from autodrive.train import run_training

    exp = cfg.experiment
    output_root = Path(str(exp.get("output_root", f"./output/experiments/{exp.name}"))).expanduser()
    output_root.mkdir(parents=True, exist_ok=True)

    base_cfg = OmegaConf.load(CONFIG_ROOT / "base.yaml")
    for item in exp.base.get("defaults", []) or []:
        base_cfg = OmegaConf.merge(base_cfg, _load_default(str(item)))
    base_body = OmegaConf.create(OmegaConf.to_container(exp.base, resolve=True))
    if "defaults" in base_body:
        del base_body["defaults"]
    base_cfg = OmegaConf.merge(base_cfg, base_body)

    # Top-level CLI overrides such as data.* from run_autodl.sh should apply to every run.
    for key in ("data", "train", "infer"):
        if key in cfg:
            base_cfg = OmegaConf.merge(base_cfg, {key: cfg[key]})
    # ``load_config`` starts from configs/base.yaml, so experiment configs always appear
    # to have top-level data/train/infer values. Re-apply the experiment-local base body
    # after those global path overrides so fields such as data.task, data.balance, and
    # data.data_root declared under experiment.base are not reset to base.yaml defaults.
    base_cfg = OmegaConf.merge(base_cfg, base_body)

    mode = str(exp.get("mode", "train_eval"))

    if bool(exp.get("prepare", True)):
        print(f"[EXPERIMENT] prepare: {exp.name}")
        prepare(base_cfg)

    eval_dirs: list[str] = []
    labels: list[str] = []
    manifest_rows: list[dict] = []
    for run in exp.runs:
        run_name = str(run.name)
        run_cfg = OmegaConf.create(OmegaConf.to_container(base_cfg, resolve=True))
        for item in run.get("defaults", []) or []:
            run_cfg = OmegaConf.merge(run_cfg, _load_default(str(item)))
        run_body = OmegaConf.create(OmegaConf.to_container(run, resolve=True))
        for key in ("name", "defaults"):
            if key in run_body:
                del run_body[key]
        run_cfg = OmegaConf.merge(run_cfg, run_body)
        run_dir = output_root / run_name
        run_cfg.train.output_dir = str(run_dir / "train")
        if "infer" not in run_cfg:
            run_cfg.infer = {}
        run_cfg.infer.output_path = str(run_dir / "predictions.json")
        OmegaConf.resolve(run_cfg)
        _snapshot_run(run_cfg, run_dir)

        run_mode = str(run.get("mode", mode))

        if bool(exp.get("prepare", True)) and not _task_file(run_cfg, str(run_cfg.infer.get("split", "test"))).exists():
            print(f"[EXPERIMENT] prepare run task: {run_name} ({run_cfg.data.task})")
            prepare(run_cfg)

        if bool(exp.get("skip_unavailable", True)) and not _model_available(run_cfg):
            print(f"[EXPERIMENT] skip unavailable model: {run_name} -> {run_cfg.model.path}")
            manifest_rows.append({
                "name": run_name,
                "status": "skipped_unavailable_model",
                "model_path": str(run_cfg.model.path),
                "run_dir": str(run_dir),
            })
            _write_manifest(output_root, str(exp.name), manifest_rows)
            continue

        final_dir = Path(run_cfg.train.output_dir) / "final"
        if run_mode in ("zeroshot", "infer_eval"):
            print(f"[EXPERIMENT] train skip zeroshot: {run_name}")
            run_cfg.model.lora_path = None
        elif final_dir.exists():
            print(f"[EXPERIMENT] train skip existing: {run_name} -> {final_dir}")
            run_cfg.model.lora_path = str(final_dir)
        else:
            print(f"[EXPERIMENT] train: {run_name}")
            run_training(run_cfg)
            run_cfg.model.lora_path = str(final_dir)
        reuse_predictions = run.get("reuse_predictions")
        if reuse_predictions and not Path(run_cfg.infer.output_path).exists():
            src = Path(str(reuse_predictions)).expanduser()
            if src.exists():
                Path(run_cfg.infer.output_path).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, run_cfg.infer.output_path)
                print(f"[EXPERIMENT] infer reuse: {run_name} <- {src}")

        if Path(run_cfg.infer.output_path).exists():
            print(f"[EXPERIMENT] infer skip existing: {run_name} -> {run_cfg.infer.output_path}")
        else:
            print(f"[EXPERIMENT] infer: {run_name}")
            run_inference(run_cfg)
        eval_dir = run_dir / "eval"
        print(f"[EXPERIMENT] eval: {run_name}")
        if str(run_cfg.data.task) in ("q6", "q6_simple", "q6_reason", "q6_cot_schema"):
            evaluate_q6(str(run_cfg.infer.output_path), str(eval_dir))
        else:
            evaluate_generic(str(run_cfg.infer.output_path), str(eval_dir))
        eval_dirs.append(str(eval_dir))
        labels.append(run_name)
        manifest_rows.append({
            "name": run_name,
            "status": "complete",
            "mode": run_mode,
            "task": str(run_cfg.data.task),
            "model_adapter": str(run_cfg.model.adapter),
            "model_path": str(run_cfg.model.path),
            "lora_path": None if run_cfg.model.get("lora_path") is None else str(run_cfg.model.lora_path),
            "run_dir": str(run_dir),
            "resolved_config": str(run_dir / "resolved_config.yaml"),
            "predictions": str(run_cfg.infer.output_path),
            "eval_dir": str(eval_dir),
            "metrics": str(eval_dir / "metrics.json"),
        })
        _write_manifest(output_root, str(exp.name), manifest_rows)

    compare_models(eval_dirs, labels, str(output_root / "comparison"))
    _write_manifest(output_root, str(exp.name), manifest_rows)
