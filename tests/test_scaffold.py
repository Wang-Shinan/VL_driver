"""CPU 冒烟测试 —— 验证架构骨架自洽（不需要 GPU / 模型权重）。

随着 P1~P6 落实，逐步把 TODO/skip 替换为真实断言。
"""

import pytest


def test_registry_basic():
    from autodrive.registry import Registry
    reg = Registry("t")
    reg.register("a")(123)
    assert reg.get("a") == 123
    assert "a" in reg
    with pytest.raises(KeyError):
        reg.get("missing")


def test_all_model_adapters_registered():
    """导入 models 包应触发 4 个适配器注册。"""
    from autodrive.models import MODELS
    import autodrive.models  # noqa: F401  触发注册
    for name in ["qwen2_5_vl", "deepseek_vl", "gemma3n", "kimi_vl"]:
        assert name in MODELS


def test_labels_dedup_consistency():
    """标签规范化是项目唯一权威实现；锁定关键样例行为。"""
    from autodrive.data.labels import UNPARSED, extract_q6_label, normalize_q6_label, parse_q6_components
    assert extract_q6_label("<SPEED PATH PLAN>maintain the current speed, go straight</SPEED PATH PLAN>") == "KEEP, STRAIGHT"
    assert normalize_q6_label("stop the car, turn left") == "STOP, LEFT_TURN"
    assert normalize_q6_label("accelerate, change to the right lane") == "ACCELERATE, RIGHT_CHANGE"
    assert normalize_q6_label("SPEED, PATH", strict=True) == f"{UNPARSED}, {UNPARSED}"
    assert extract_q6_label("turn left because traffic is clear\n<SPEED PATH PLAN>KEEP, STRAIGHT</SPEED PATH PLAN>", strict=True) == "KEEP, STRAIGHT"
    assert parse_q6_components("KEEP, STRAIGHT") == ("KEEP", "STRAIGHT")


def test_cli_parser_builds():
    """CLI 子命令解析可构建（实现未完成不影响 parse）。"""
    from autodrive.cli import build_parser
    args = build_parser().parse_args(["train", "--config", "x.yaml", "--set", "train.lr=1e-4"])
    assert args.command == "train"
    assert args.overrides == ["train.lr=1e-4"]


def test_config_merge():
    from autodrive.config import load_config
    cfg = load_config("configs/experiments/qwen7b_lora_sft.yaml")
    assert cfg.model.adapter == "qwen2_5_vl"
    assert cfg.peft.method == "lora"
    assert cfg.train.algo == "sft"
    assert cfg.model.attn_impl == "eager"
    assert cfg.train.dataloader_num_workers == 0
