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
    assert extract_q6_label("maintain speed, straight", strict=True) == "KEEP, STRAIGHT"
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


def test_balanced_subset_downsamples_each_label():
    from autodrive.data.prepare import balance_data
    rows = (
        [{"id": f"a{i}", "_label": "KEEP, STRAIGHT"} for i in range(5)]
        + [{"id": f"b{i}", "_label": "STOP, LEFT_TURN"} for i in range(3)]
        + [{"id": "c0", "_label": "ACCELERATE, RIGHT_CHANGE"}]
    )
    out = balance_data(
        rows,
        "balanced_subset",
        seed=7,
        samples_per_label=2,
        min_samples_per_label=2,
    )
    labels = [x["_label"] for x in out]
    assert len(out) == 4
    assert labels.count("KEEP, STRAIGHT") == 2
    assert labels.count("STOP, LEFT_TURN") == 2
    assert "ACCELERATE, RIGHT_CHANGE" not in labels


def test_schema_cot_prediction_normalizes_to_q6_tag():
    from autodrive.inference import _normalize_schema_prediction

    raw = """
    {
      "objects": ["lead vehicle", "traffic light"],
      "road_layout": "straight lane",
      "traffic_signals": "green light",
      "temporal_evidence": "lead vehicle keeps distance",
      "risk_assessment": "safe to maintain",
      "speed_decision": "KEEP",
      "path_decision": "STRAIGHT"
    }
    """
    out = _normalize_schema_prediction(raw)
    assert "<DRIVING REASONING>" in out
    assert "<SPEED PATH PLAN>KEEP, STRAIGHT</SPEED PATH PLAN>" in out


def test_schema_cot_prediction_repairs_enum_text():
    from autodrive.inference import _normalize_schema_prediction

    out = _normalize_schema_prediction("Final decision: DECELERATE and RIGHT_CHANGE.")
    assert "<SPEED PATH PLAN>DECELERATE, RIGHT_CHANGE</SPEED PATH PLAN>" in out
