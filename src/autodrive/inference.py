"""推理 —— 迁移自 legacy/inference.py，改为走 ModelAdapter（支持任意模型 + LoRA）。

模式：single（单图/多视角）/ dataset（整测试集批量推理，输出 predictions.json）。
"""

from __future__ import annotations

import json
import re
from enum import Enum

from omegaconf import DictConfig
from pydantic import BaseModel, Field, ValidationError


class SpeedDecision(str, Enum):
    KEEP = "KEEP"
    ACCELERATE = "ACCELERATE"
    DECELERATE = "DECELERATE"
    STOP = "STOP"


class PathDecision(str, Enum):
    STRAIGHT = "STRAIGHT"
    RIGHT_CHANGE = "RIGHT_CHANGE"
    LEFT_CHANGE = "LEFT_CHANGE"
    RIGHT_TURN = "RIGHT_TURN"
    LEFT_TURN = "LEFT_TURN"


class Q6ReasoningSchema(BaseModel):
    objects: list[str] = Field(default_factory=list)
    road_layout: str = ""
    traffic_signals: str = ""
    temporal_evidence: str = ""
    risk_assessment: str = ""
    speed_decision: SpeedDecision
    path_decision: PathDecision


def run_inference(cfg: DictConfig) -> None:
    """Run dataset inference and write predictions.json."""
    from pathlib import Path

    import torch
    from peft import PeftModel

    from autodrive.data.visual import build_visual_sample
    from autodrive.models import get_adapter

    task = str(cfg.data.task)
    data_root = Path(str(cfg.data.data_root)).expanduser() / task
    split = str(cfg.get("infer", {}).get("split", "test"))
    data_path = Path(str(cfg.get("infer", {}).get("data_path", data_root / f"{task}_{split}.json"))).expanduser()
    if not data_path.exists():
        raise FileNotFoundError(f"找不到推理数据，请先运行 prepare: {data_path}")
    data = json.loads(data_path.read_text(encoding="utf-8"))
    max_samples = cfg.get("infer", {}).get("max_samples")
    if max_samples:
        data = data[: int(max_samples)]
    output_path = Path(str(cfg.get("infer", {}).get("output_path", Path(cfg.train.output_dir) / "predictions.json"))).expanduser()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    results = []
    if output_path.exists():
        try:
            results = json.loads(output_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            results = []
    def _sample_id(index: int, sample: dict) -> str:
        return str(sample.get("id", f"sample_{index}"))

    def _sample_key(index: int, sample: dict) -> str:
        return f"{index}:{_sample_id(index, sample)}"

    done_keys = {
        str(item.get("_sample_key", f"{item.get('index', i)}:{item.get('id', f'sample_{i}')}"))
        for i, item in enumerate(results)
    }
    remaining = [
        (i, item)
        for i, item in enumerate(data)
        if _sample_key(i, item) not in done_keys
    ]
    if not remaining:
        print(f"[DONE] 推理已存在，跳过: {len(results)} 条 -> {output_path}")
        return

    adapter = get_adapter(str(cfg.model.adapter))
    model, processor = adapter.load(cfg)
    lora_path = cfg.model.get("lora_path")
    if lora_path:
        model = PeftModel.from_pretrained(model, str(Path(str(lora_path)).expanduser()))
        model = model.merge_and_unload()
    model.eval()

    save_every = int(cfg.get("infer", {}).get("save_every", 10))
    constrain = bool(cfg.get("infer", {}).get("constrain", False))
    prefix_fn = _build_q6_constraint_fn(processor.tokenizer) if constrain and not bool(cfg.get("infer", {}).get("schema_output", False)) else None
    rep_penalty = float(cfg.get("infer", {}).get("repetition_penalty", 1.0))
    for i, item in enumerate(data):
        sample_id = _sample_id(i, item)
        sample_key = _sample_key(i, item)
        if sample_key in done_keys:
            continue
        user_text = item["conversations"][0]["value"]
        if not bool(cfg.data.get("use_text", True)):
            user_text = "Analyze the driving scene and predict the SPEED and PATH plan."
        _style = str(cfg.get("infer", {}).get("prompt_style", "q6_plan"))
        if str(cfg.data.task) in ("q6", "q6_simple", "q6_reason", "q6_cot_schema"):
            if _style in ("q6_cot", "q6_temporal_cot_schema"):
                user_text = _q6_temporal_cot_prompt(
                    user_text,
                    bool(cfg.data.get("use_text", True)),
                    str(cfg.data.vision.mode),
                    schema_output=bool(cfg.get("infer", {}).get("schema_output", _style == "q6_temporal_cot_schema")),
                )
            elif _style == "q6_plan":
                user_text = _q6_prompt(user_text, bool(cfg.data.get("use_text", True)), str(cfg.data.vision.mode))
        visual = build_visual_sample(item, cfg)
        messages = adapter.build_messages(user_text, visual, None)
        if hasattr(adapter, "prepare_generation_inputs"):
            inputs = adapter.prepare_generation_inputs(processor, messages, model, for_training=False)
        else:
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            image_inputs, video_inputs = adapter.process_vision_info(messages)
            inputs = processor(
                text=[text],
                images=image_inputs or None,
                videos=video_inputs or None,
                padding=True,
                return_tensors="pt",
            )
            if torch.cuda.is_available():
                inputs = inputs.to(model.device)
        gen_kwargs = dict(
            max_new_tokens=int(cfg.get("infer", {}).get("max_new_tokens", 128)),
            temperature=float(cfg.get("infer", {}).get("temperature", 0.0)),
            do_sample=float(cfg.get("infer", {}).get("temperature", 0.0)) > 0,
        )
        if rep_penalty and rep_penalty != 1.0:
            gen_kwargs["repetition_penalty"] = rep_penalty
        if prefix_fn is not None:
            gen_kwargs["prefix_allowed_tokens_fn"] = prefix_fn
        with torch.no_grad():
            out_ids = model.generate(**inputs, **gen_kwargs)
        input_len = inputs["input_ids"].shape[1]
        if hasattr(adapter, "decode_generation"):
            pred = adapter.decode_generation(processor, out_ids, input_len)
        else:
            gen_ids = out_ids[:, input_len:]
            pred = processor.batch_decode(gen_ids, skip_special_tokens=True)[0].strip()
        raw_pred = pred
        if bool(cfg.get("infer", {}).get("schema_output", False)):
            pred = _normalize_schema_prediction(pred)
        results.append({
            "id": sample_id,
            "index": i,
            "_sample_key": sample_key,
            "prediction": pred,
            "raw_prediction": raw_pred,
            "ground_truth": item["conversations"][1]["value"],
            "image": item.get("image", ""),
        })
        done_keys.add(sample_key)
        if len(results) % save_every == 0:
            output_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"[Progress] {len(results)}/{len(data)} -> {output_path}", flush=True)
    output_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DONE] 推理完成: {len(results)} 条 -> {output_path}")


def _q6_prompt(original: str, use_text: bool, vision_mode: str) -> str:
    context = ""
    if use_text:
        m = re.search(r"Your current speed is .*?navigation command is '[^']+'", original)
        if m:
            context = m.group(0) + ". "
    image_desc = "the front camera image" if vision_mode == "single" else "the provided camera images"
    return (
        f"Given {image_desc}. {context}"
        "Predict the driving plan for the next three seconds. "
        "SPEED must be one of KEEP, ACCELERATE, DECELERATE, STOP. "
        "PATH must be one of STRAIGHT, RIGHT_CHANGE, LEFT_CHANGE, RIGHT_TURN, LEFT_TURN. "
        "Answer exactly in this format and nothing else: "
        "<SPEED PATH PLAN>SPEED, PATH</SPEED PATH PLAN>."
    )


def _q6_temporal_cot_prompt(original: str, use_text: bool, vision_mode: str, schema_output: bool = True) -> str:
    context = ""
    if use_text:
        m = re.search(r"Your current speed is .*?navigation command is '[^']+'", original)
        if m:
            context = m.group(0) + ". "
    if vision_mode in ("video", "multiview_video"):
        image_desc = "the temporal frames from oldest to current; never use future frames"
    elif vision_mode == "single":
        image_desc = "the current front camera image"
    else:
        image_desc = "the current synchronized camera views"
    if schema_output:
        schema = _schema_instructions()
        return (
            f"Given {image_desc}. {context}"
            "First reason about the driving scene before choosing the q6 action. "
            "Inspect: (1) relevant objects and their motion, (2) road/lane layout, "
            "(3) traffic lights, signs, crosswalks, and turn restrictions, "
            "(4) temporal evidence from previous frames to the current frame, "
            "(5) collision or rule risks. "
            "Then decide the next-three-second plan. "
            "Do not choose a lane change or acceleration unless the visual evidence supports it. "
            f"{schema}"
        )
    return (
        f"Given {image_desc}. {context}"
        "Think step by step about objects, road layout, traffic lights/signs, temporal motion, "
        "and safety risks. Finish with exactly one final tag: "
        "<SPEED PATH PLAN>SPEED, PATH</SPEED PATH PLAN>."
    )


def _schema_instructions() -> str:
    try:
        from langchain_core.output_parsers import PydanticOutputParser

        parser = PydanticOutputParser(pydantic_object=Q6ReasoningSchema)
        format_instructions = parser.get_format_instructions()
    except Exception:
        format_instructions = json.dumps(Q6ReasoningSchema.model_json_schema(), ensure_ascii=False)
    return (
        "Return only valid JSON matching this schema. No markdown, no extra text. "
        f"{format_instructions} "
        "Allowed speed_decision values: KEEP, ACCELERATE, DECELERATE, STOP. "
        "Allowed path_decision values: STRAIGHT, RIGHT_CHANGE, LEFT_CHANGE, RIGHT_TURN, LEFT_TURN."
    )


def _normalize_schema_prediction(text: str) -> str:
    parsed = _parse_schema_prediction(text)
    if parsed is None:
        return text
    reason = (
        "Objects: " + "; ".join(parsed.objects[:8]) + "\n"
        f"Road: {parsed.road_layout}\n"
        f"Signals: {parsed.traffic_signals}\n"
        f"Temporal: {parsed.temporal_evidence}\n"
        f"Risk: {parsed.risk_assessment}"
    ).strip()
    label = f"{parsed.speed_decision.value}, {parsed.path_decision.value}"
    return f"<DRIVING REASONING>{reason}</DRIVING REASONING>\n<SPEED PATH PLAN>{label}</SPEED PATH PLAN>"


def _parse_schema_prediction(text: str) -> Q6ReasoningSchema | None:
    candidates = [text]
    match = re.search(r"\{.*\}", text or "", flags=re.DOTALL)
    if match:
        candidates.insert(0, match.group(0))
    for candidate in candidates:
        try:
            return Q6ReasoningSchema.model_validate_json(candidate)
        except (ValidationError, ValueError):
            try:
                return Q6ReasoningSchema.model_validate(json.loads(candidate))
            except Exception:
                continue
    speed = _extract_enum(text, [x.value for x in SpeedDecision])
    path = _extract_enum(text, [x.value for x in PathDecision])
    if speed and path:
        return Q6ReasoningSchema(
            objects=[],
            road_layout="",
            traffic_signals="",
            temporal_evidence="",
            risk_assessment=(text or "").strip()[:1000],
            speed_decision=SpeedDecision(speed),
            path_decision=PathDecision(path),
        )
    return None


def _extract_enum(text: str, values: list[str]) -> str | None:
    normalized = (text or "").upper().replace(" ", "_")
    for value in values:
        if re.search(rf"(?<![A-Z0-9]){re.escape(value)}(?![A-Z0-9])", normalized):
            return value
    return None


def _build_q6_constraint_fn(tokenizer):
    """Constrain short non-schema decoding to characters used by q6 tags.

    Schema CoT uses JSON parsing/normalization instead because hard-constraining full
    free-form reasoning would remove the useful explanatory text.
    """
    allowed_chars = set("<>/ SPEEDATHPLN,KIURCG_YOM")
    allowed = []
    for token_id in range(len(tokenizer)):
        piece = tokenizer.decode([token_id], skip_special_tokens=False)
        if piece and all(ch.upper() in allowed_chars for ch in piece):
            allowed.append(token_id)
    eos = tokenizer.eos_token_id
    if eos is not None:
        allowed.append(eos)

    def _prefix_allowed_tokens_fn(_batch_id: int, _input_ids):
        return allowed

    return _prefix_allowed_tokens_fn
