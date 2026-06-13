"""配置系统 —— 基于 OmegaConf 的多文件合并 + CLI override。

合并顺序（后者覆盖前者）::

    base.yaml  ←  models/<model>.yaml  ←  peft/<method>.yaml  ←  train/<algo>.yaml  ←  --set k=v

experiment 配置可以直接用 `defaults:` 列出要合并的子配置（见 configs/experiments/）。

约定的顶层字段（schema 见 configs/base.yaml）：
- ``model``  : {adapter, path, max_pixels, attn_impl, dtype, ...}
- ``peft``   : {method, rank, alpha, dropout, target_modules, ...}
- ``data``   : {task, sharegpt_dir, scenes_dir, data_root, num_images, ...}
- ``train``  : {algo, output_dir, epochs, batch_size, grad_accum, lr, max_length, ...}
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from omegaconf import DictConfig, OmegaConf

CONFIG_ROOT = Path(__file__).resolve().parents[2] / "configs"


def load_config(path: str | Path, overrides: Sequence[str] | None = None) -> DictConfig:
    """加载一个实验配置，递归合并其 ``defaults`` 引用，再套用 CLI override。
    """

    cfg_path = _resolve_config_path(path)
    base = OmegaConf.load(CONFIG_ROOT / "base.yaml")
    entry = OmegaConf.load(cfg_path)
    merged = OmegaConf.merge(base, _merge_defaults(entry), entry)
    if "defaults" in merged:
        del merged["defaults"]
    if overrides:
        merged = OmegaConf.merge(merged, OmegaConf.from_dotlist(list(overrides)))
    OmegaConf.resolve(merged)
    return merged


def _merge_defaults(cfg: DictConfig) -> DictConfig:
    """处理 `defaults:` 列表，按顺序把子配置合并进来。"""
    merged = OmegaConf.create()
    for item in cfg.get("defaults", []) or []:
        child = _resolve_config_path(f"{item}.yaml" if not str(item).endswith(".yaml") else item)
        merged = OmegaConf.merge(merged, OmegaConf.load(child))
    return merged


def _resolve_config_path(path: str | Path) -> Path:
    p = Path(path).expanduser()
    if p.is_file():
        return p
    candidate = CONFIG_ROOT / p
    if candidate.is_file():
        return candidate
    raise FileNotFoundError(f"配置文件不存在: {path}")


def save_config(cfg: DictConfig, path: str | Path) -> None:
    """把最终生效的配置快照写到实验输出目录（便于复现）。"""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, path)
