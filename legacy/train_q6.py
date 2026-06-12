#!/usr/bin/env python3
"""
Qwen2.5-VL-7B LoRA 微调 - SUSCAPE q6 驾驶规划
v3：pad pixel_values 为规则 tensor + DataCollatorForSeq2Seq
"""

import os, json, argparse, warnings
os.environ["TOKENIZERS_PARALLELISM"] = "false"
warnings.filterwarnings("ignore")

import torch
from torch.utils.data import Dataset as TorchDataset
from transformers import (
    AutoProcessor,
    Qwen2_5_VLForConditionalGeneration,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq,
)
from peft import LoraConfig, get_peft_model, TaskType
from qwen_vl_utils import process_vision_info


CAMERA_NAMES = ["front", "front_right", "front_left", "rear", "rear_left", "rear_right"]


class SuScapeQ6Dataset(TorchDataset):
    """q6 驾驶规划，支持单图或多图。图片统一 pad 到 6 张。"""

    def __init__(self, data_path: str, processor, max_length: int = 2048,
                 max_pixels: int = 1003520, num_images: int = 6,
                 verbose: bool = True):
        with open(data_path, "r", encoding="utf-8") as f:
            self.data = json.load(f)
        self.processor = processor
        self.max_length = max_length
        self.max_pixels = max_pixels
        self.num_images = num_images
        self._cache = {}
        if verbose:
            print(f"[Dataset] {len(self.data)} 条, 每条 {num_images} 张图")

    def _load_images(self, front_path: str) -> list:
        scene_dir = os.path.dirname(os.path.dirname(front_path))
        if scene_dir in self._cache:
            return self._cache[scene_dir]

        imgs = []
        for cam in CAMERA_NAMES:
            cam_dir = os.path.join(scene_dir, "camera", cam)
            if os.path.isdir(cam_dir):
                files = sorted(os.listdir(cam_dir))
                if files:
                    imgs.append(os.path.join(cam_dir, files[min(7, len(files)-1)]))
                else:
                    imgs.append(None)
            else:
                imgs.append(None)

        # 回退：至少有一张图
        valid = [p for p in imgs if p is not None]
        if len(valid) == 0:
            imgs = [front_path] + [None] * 5
        elif len(valid) == 1:
            imgs = [valid[0]] + [None] * 5
        else:
            for i in range(len(imgs)):
                if imgs[i] is None:
                    imgs[i] = valid[min(i, len(valid)-1)]

        self._cache[scene_dir] = imgs
        return imgs

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx: int):
        item = self.data[idx]
        front_path = item["image"]
        convs = item["conversations"]
        user_text = convs[0]["value"]
        assistant_text = convs[1]["value"]

        # 获取图片列表
        all_imgs = self._load_images(front_path)
        valid_imgs = [p for p in all_imgs if p]

        # 构建 messages：替换 <image> 为真实路径
        parts = []
        segs = user_text.split("<image>")
        img_idx = 0
        for i, seg in enumerate(segs):
            if seg.strip():
                parts.append(seg.strip())
            if i < len(segs) - 1:
                if img_idx < len(valid_imgs):
                    parts.append({"type": "image", "image": valid_imgs[img_idx]})
                    img_idx += 1
                else:
                    parts.append({"type": "image", "image": front_path})

        messages = [
            {"role": "user", "content": parts},
            {"role": "assistant", "content": assistant_text},
        ]

        # Process
        prompt = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, _ = process_vision_info(messages)
        if not image_inputs:
            image_inputs = None

        inputs = self.processor(
            text=[prompt],
            images=image_inputs,
            padding=True,
            return_tensors="pt",
            max_length=self.max_length,
            truncation=True,
        )
        inputs = {k: v.squeeze(0) for k, v in inputs.items()}

        # Labels
        labels = inputs["input_ids"].clone()
        labels[labels == self.processor.tokenizer.pad_token_id] = -100

        # 只在 assistant 位置之后计算 loss
        input_ids = inputs["input_ids"].tolist()
        marker = self.processor.tokenizer.encode("<|im_start|>assistant", add_special_tokens=False)
        for i in range(len(input_ids) - len(marker), -1, -1):
            if input_ids[i:i+len(marker)] == marker:
                labels[:i + len(marker)] = -100
                break
        inputs["labels"] = labels

        # pixel_values: 已经是单tensor或list
        return inputs


def custom_collate_fn(features):
    """处理变长 pixel_values"""
    batch = {}
    keys = list(features[0].keys())

    for key in keys:
        vals = [f[key] for f in features]

        if key in ("pixel_values", "image_grid_thw"):
            # 不 stack，保持原样（可能是 list of tensors）
            batch[key] = vals
        elif key == "labels":
            max_len = max(v.shape[0] for v in vals)
            padded = []
            for v in vals:
                if v.shape[0] < max_len:
                    pad = torch.full((max_len - v.shape[0],), -100, dtype=v.dtype)
                    padded.append(torch.cat([v, pad]))
                else:
                    padded.append(v)
            batch[key] = torch.stack(padded)
        elif key == "input_ids":
            # pad input_ids
            pad_id = vals[0].new_full((1,), vals[0].max().item() + 1)
            max_len = max(v.shape[0] for v in vals)
            padded = []
            for v in vals:
                if v.shape[0] < max_len:
                    pad = pad_id.repeat(max_len - v.shape[0])
                    padded.append(torch.cat([v, pad]))
                else:
                    padded.append(v)
            batch[key] = torch.stack(padded)
        elif key == "attention_mask":
            max_len = max(v.shape[0] for v in vals)
            padded = []
            for v in vals:
                if v.shape[0] < max_len:
                    pad = torch.zeros(max_len - v.shape[0], dtype=v.dtype)
                    padded.append(torch.cat([v, pad]))
                else:
                    padded.append(v)
            batch[key] = torch.stack(padded)
        else:
            try:
                batch[key] = torch.stack(vals)
            except Exception:
                batch[key] = vals

    return batch


def train(args):
    from huggingface_hub import snapshot_download
    import torch.nn.functional as F

    # 关键：禁用 HuggingFace repo ID 严格校验（新版 transformers 要求）
    os.environ["HF_HUB_DISABLE_STRICT_VALIDATION"] = "1"
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"

    print(f"[INFO] 模型: {args.model_name}")

    # 解析本地路径（支持 /root/autodl-tmp/... 这种绝对路径）
    resolved_path = args.model_name
    if os.path.isdir(args.model_name):
        resolved_path = os.path.abspath(args.model_name)
        print(f"[INFO] 本地路径: {resolved_path}")
    else:
        # 尝试从 HuggingFace 缓存解析
        try:
            resolved_path = snapshot_download(
                args.model_name,
                local_files_only=True,
            )
            print(f"[INFO] 从缓存解析: {resolved_path}")
        except Exception as e:
            print(f"[WARN] 缓存解析失败: {e}，使用原路径")

    processor = AutoProcessor.from_pretrained(
        resolved_path,
        max_pixels=args.max_pixels,
        trust_remote_code=True,
    )

    print("[INFO] 加载 Qwen2.5-VL-7B（eager attention）...")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        resolved_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="eager",
        trust_remote_code=True,
    )

    lora_config = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                       "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    train_ds = SuScapeQ6Dataset(args.train_data, processor, args.max_length, args.max_pixels)
    val_ds = None
    if args.val_data and os.path.exists(args.val_data):
        val_ds = SuScapeQ6Dataset(args.val_data, processor, args.max_length, args.max_pixels, verbose=False)

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.num_epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate,
        warmup_ratio=0.05,
        bf16=True,
        logging_steps=5,
        save_strategy="epoch",
        eval_strategy="epoch" if val_ds else "no",
        save_total_limit=2,
        gradient_checkpointing=True,
        report_to="tensorboard",
        remove_unused_columns=False,
        dataloader_num_workers=0,
        dataloader_pin_memory=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=custom_collate_fn,
        processing_class=processor,
    )

    print("\n" + "=" * 50)
    print("  开始训练！")
    print("=" * 50 + "\n")
    trainer.train()
    trainer.save_model(os.path.join(args.output_dir, "final"))
    print(f"\n[DONE] 模型: {args.output_dir}/final")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="/root/autodl-tmp/model_cache/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--train_data", type=str, required=True)
    parser.add_argument("--val_data", type=str, default=None)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--lora_rank", type=int, default=32)
    parser.add_argument("--lora_alpha", type=int, default=64)
    parser.add_argument("--num_epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--grad_accum", type=int, default=16)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--max_length", type=int, default=2048)
    parser.add_argument("--max_pixels", type=int, default=1003520)
    args = parser.parse_args()
    train(args)
