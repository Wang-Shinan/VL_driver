# 实现路线图（P0 已完成 → P1–P6 待实现）

骨架阶段 **P0 已完成**：包结构 / 注册表 / 配置体系 / ModelAdapter + 视觉接口(VisualSample) /
统一 CLI / 评估(含 LLM 裁判) / 测试。下面是把每个骨架 `TODO(Px)` 填实的计划。

> 设备策略：Mac 无 CUDA → 本地只跑 CPU 冒烟(配置/注册表/标签/采样/评估)；
> 正式训练/推理在 AutoDL(`ssh dl`，模型在 `/root/autodl-fs/hf_models/`)。

---

## P1 — 配置合并 + Qwen 适配器（让 CLI 端到端可跑）

**目标**：single-run 配置能加载合并，Qwen2.5-VL 能加载、构造 messages、编码并算 loss。

- `config.py::load_config`：base ← `defaults:` 列出的子配置 ← 入口配置 ← `--set` override；`OmegaConf.resolve`。
- `cli.py`：**experiment 命令走单独分支**（不复用 single-run `load_config`）——修 review 项①。
- `models/qwen2_5_vl.py`：从 `legacy/train_q6.py` 迁移
  - `load()`：本地路径/HF id 解析、dtype、device_map、attn_impl、量化分支、**CPU 回退**
  - `build_messages()`：`VisualSample.images→{type:image}`、`frames→{type:video,fps}`
  - `process_vision_info()`：用官方 `qwen_vl_utils`
  - `encode()` + `mask_prompt_labels()`：assistant-only loss mask（`<|im_start|>assistant` 定位）
- `pyproject.toml`：去掉无效的 `package-data ../configs`——修 review 项④。
- 新增 `configs/autodl.yaml`：覆盖 `model.path=/root/autodl-fs/hf_models/...`、`data.scenes_dir/sharegpt_dir=/root/autodl-fs/...`。

**验证**：`load_config` 合并断言（启用 tests 里 skip 的 `test_config_merge`）；
AutoDL 上 `autodrive infer --config ...` 单条 zero-shot 跑通。

---

## P2 — 数据管道 + 统一 SFT + PEFT 注册表（核心训练闭环）

**目标**：能产出训练数据、能 LoRA 微调 Qwen。

- `data/tasks.py`：登记 q1–q9（当前只挂了 q3/q4/q6）；接上 `clean_*` 函数。
- `data/prepare.py`：迁移 `legacy/prepare_data.py`——清洗(调 `data/labels.py`)、`fix_image_paths`、分层 split、balance(仅 train)、保存 sharegpt/ms_swift + stats。
- `data/visual.py`：实现 `build_visual_sample()`（按 `data.vision` 选视角/帧）+ `sample_temporal_frames()`（**窗口截止于锚点，禁未来帧**）+ 缺失回退。
- `data/dataset.py`：`__getitem__` → `build_visual_sample → adapter.build_messages → adapter.encode`；`use_text=False` 时重建去文本 prompt（Exp7）。
- `data/collator.py`：迁移 `legacy/train_q6.py::custom_collate_fn`（pixel_values 不 stack；input_ids/labels/mask 右 pad）。
- `peft_methods.py`：`build_peft_config` 实现 lora/qlora/dora/ia3 + `quantization_config_for`（QLoRA nf4）。
- `train/sft.py`：统一 SFT（adapter.load → peft → dataset → Trainer(collator) → save）。

**验证**：CPU 上 `data/visual.py` 采样断言（含"未取未来帧"用例）、`dataset.__getitem__` 张量形状、collator 变长 batch；AutoDL 上 `autodrive train --config configs/experiments/qwen7b_lora_sft.yaml` 跑 2 step。

---

## P3 — 推理 + 评估 + LLM 裁判 + CLI 接通

**目标**：能批量推理出 predictions、能算全套指标、能对比。

- `inference.py`：迁移 `legacy/inference.py`，走 adapter；支持 LoRA 加载(merge)；dataset 批量 → predictions.json。
- `eval/metrics.py`：迁移 `legacy/evaluate.py`，标签提取改调 `data/labels.py`；q6 joint/SPEED/PATH accuracy+macro-F1、解析失败率、compare。
- `eval/plots.py`：混淆矩阵 + 对比柱状图。
- `eval/llm_judge.py`：实现 `judge_one/judge_dataset`（OpenAI 兼容客户端，给 q3）。
- `cli.py`：`eval` 子命令加参数校验（无 `--predictions` 且非 compare 时友好报错）。

**验证**：用伪造 predictions.json 跑 `autodrive eval`，确认 metrics.json + 混淆矩阵图生成；q3 裁判用少量样本试跑（需 API key）。

---

## P4 — 偏好类 RLHF（Exp9：DPO/ORPO/KTO + reward）

**目标**：能从 q6 标签合成偏好数据并跑偏好优化。

- `data/preference.py`：实现 `build_preference_dataset`（chosen=GT，rejected=改 speed 或 path 的错误决策）；输出 DPO/ORPO 的 `{prompt,chosen,rejected}` 与 KTO 的 `{prompt,completion,label}`。
- **接入 CLI**——修 review 项②：`prepare` 加 `--make-preference`，或 `train.algo` 为偏好类时自动合成。
- `train/rlhf.py`：trl `DPOTrainer/ORPOTrainer/KTOTrainer`，复用 adapter 加载与 PEFT。
- `train/reward.py`：trl `RewardTrainer`。
- PPO 仍留 stretch（不实现）。

**验证**：偏好数据生成断言（rejected≠chosen、标签合法）；AutoDL 上 DPO 跑 2 step。

---

## P5 — 配置化收敛 + 对比实验运行器（Exp1–9）

**目标**：一条命令跑完一组对比并自动汇总。

- `experiments.py`：读 `experiment.{base,runs}` 配置，逐 run 内部调用 `run_training/run_inference/eval.*`（不用 subprocess），末尾 `compare_models` 汇总表+图。
- 补齐实验配置：`configs/experiments/` 加 Exp1(3B/7B)、Exp6(finetune-vs-zeroshot, Scheme A)、Exp7(use_text 开关)、Exp5(vision.mode 三档) 等组。
- `scripts/run_autodl.sh`：按需把 `autodl-fs` 路径注入 config（`--set` 或叠加 `configs/autodl.yaml`）。

**验证**：AutoDL 上 `autodrive experiment --config configs/experiments/compare_peft_methods.yaml` 出 comparison.png。

---

## P6 — 新模型适配器 + 收尾

**目标**：补齐 DeepSeek-VL / Gemma 3n E4B / Kimi-VL（用户下载好权重后）。

- 各 adapter 填实 `load/build_messages/process_vision_info/encode` + 核对 lora targets / assistant_marker / chat 模板。
- 占位 config 填 `model.path`。
- 删除 `legacy/`；README「实现进度」表更新为 ✅。

**验证**：每个新模型在 AutoDL 上 zero-shot 单条推理跑通 → 再纳入 Scheme B 对比。

---

## 实验 → 配置映射（报告用）

| 实验 | 变量 | 怎么实现 |
|------|------|---------|
| Exp1 模型大小 | 3B/7B | 切 `configs/models/qwen2_5_vl_{3b,7b}` |
| Exp2 不同模型 | 4 个 VLM | 切 `configs/models/*`（P6） |
| Exp3 LoRA 秩 | 16/32/64 | `--set peft.rank=` |
| Exp4 PEFT 方法 | lora/qlora/dora/ia3 | 切 `configs/peft/*` |
| Exp5 视觉输入 | 单图/6视角/视频 | `--set data.vision.mode=` / `num_frames=` |
| Exp6 微调vs不微调 | LoRA vs zero-shot | infer 带/不带 lora_path（Scheme A） |
| Exp7 有无文本 | 文本 vs 仅图像 | `--set data.use_text=false` |
| Exp8 标签格式 | q6 vs q6_simple | `--set data.task=` |
| Exp9 训练算法 | SFT vs DPO/ORPO/KTO | 切 `configs/train/*` |
