"""推理 —— 迁移自 legacy/inference.py，改为走 ModelAdapter（支持任意模型 + LoRA）。

模式：single（单图/多视角）/ dataset（整测试集批量推理，输出 predictions.json）。
"""

from __future__ import annotations

from omegaconf import DictConfig


def run_inference(cfg: DictConfig) -> None:
    """Run dataset inference and write predictions.json."""
    import json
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
    for i, item in enumerate(data):
        sample_id = _sample_id(i, item)
        sample_key = _sample_key(i, item)
        if sample_key in done_keys:
            continue
        user_text = item["conversations"][0]["value"]
        if not bool(cfg.data.get("use_text", True)):
            user_text = "Analyze the driving scene and predict the SPEED and PATH plan."
        if str(cfg.data.task) in ("q6", "q6_simple") and str(cfg.get("infer", {}).get("prompt_style", "q6_plan")) == "q6_plan":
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
        with torch.no_grad():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=int(cfg.get("infer", {}).get("max_new_tokens", 128)),
                temperature=float(cfg.get("infer", {}).get("temperature", 0.0)),
                do_sample=float(cfg.get("infer", {}).get("temperature", 0.0)) > 0,
            )
        input_len = inputs["input_ids"].shape[1]
        if hasattr(adapter, "decode_generation"):
            pred = adapter.decode_generation(processor, out_ids, input_len)
        else:
            gen_ids = out_ids[:, input_len:]
            pred = processor.batch_decode(gen_ids, skip_special_tokens=True)[0].strip()
        results.append({
            "id": sample_id,
            "index": i,
            "_sample_key": sample_key,
            "prediction": pred,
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
    import re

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
