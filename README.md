# Autodrive VLM

面向 SuScape 自动驾驶场景的多模态行为决策实验框架。项目把 **模型、视觉输入、标签格式、PEFT 方法、SFT/RLHF 训练算法** 都配置化，统一通过 `autodrive` CLI 运行，用于系统比较不同设置下的速度与路径决策能力。

核心任务是 q6：给定车辆周围视觉输入、当前速度和导航信息，预测未来 3 秒的驾驶决策。

- SPEED：`KEEP` / `ACCELERATE` / `DECELERATE` / `STOP`
- PATH：`STRAIGHT` / `RIGHT_TURN` / `LEFT_TURN` / `RIGHT_CHANGE` / `LEFT_CHANGE`

## 当前结论

本仓库已经完成端到端重构、严格评测、SFT/ORPO 实验矩阵与报告材料整理。最终结果见 [docs/results.md](docs/results.md)，课程报告见 [docs/report.pdf](docs/report.pdf)，演示稿见 [autodrive_presentation.pptx](autodrive_presentation.pptx)。

评测口径非常重要：

- 预测解析失败记为 `UNPARSED`，不再兜底成多数类。
- 头条指标使用 `speed macro-F1`、`path macro-F1` 和少数类 recall。
- `joint accuracy` 只作参考，因为测试集约 75% 是 `KEEP, STRAIGHT`，直接看 joint accuracy 会高估模型能力。

当前最有代表性的结果如下，完整 28 个 run 见结果文档。

| Run | 设置 | joint acc | speed F1 | path F1 | parse fail |
|---|---|---:|---:|---:|---:|
| `qwen3b_lora_rank16_q7_orpo_1epoch` | Qwen3B + LoRA r16 + q7 偏好 ORPO | 0.829 | **0.460** | 0.367 | 0.000 |
| `qwen3b_single_lora_rank16_cot_schema_2epoch` | Qwen3B + CoT schema + LoRA r16 | 0.764 | **0.460** | 0.377 | 0.000 |
| `qwen3b_lora_rank16_balanced_subset_2epoch` | Qwen3B + balanced subset + LoRA r16 | 0.729 | 0.446 | **0.399** | 0.000 |
| `qwen3b_dora_rank32_balanced_subset_2epoch` | Qwen3B + balanced subset + DoRA r32 | 0.685 | 0.447 | 0.287 | 0.000 |
| `qwen2_5_vl_3b_zeroshot` | Qwen3B zero-shot | 0.708 | 0.233 | 0.282 | 0.000 |
| `qwen2_5_vl_7b_zeroshot` | Qwen7B zero-shot | 0.162 | 0.117 | 0.170 | 0.200 |

主要观察：

- 原始高 joint accuracy 很多来自多数类偏置；严格解析后，macro-F1 才能反映真实能力。
- `balanced_subset` 比全量上采样更稳定；全量 `upsample` 会过度矫正，容易把多数类带崩。
- 训练步数比一开始预期更关键；80 step 基本欠拟合，300 step 起有效，2 epoch 更稳。
- `ACCELERATE` 和变道样本极少，且单帧本身难判，是当前数据上限而不是单纯模型问题。
- q7 轨迹离线构造偏好数据后，ORPO 能作为轻量 RLHF/偏好优化实验，主要改善校准。

## 仓库结构

```text
AILM/
├── pyproject.toml
├── README.md
├── configs/
│   ├── base.yaml
│   ├── autodl.yaml
│   ├── models/          # Qwen / Gemma / DeepSeek / Kimi 模型配置
│   ├── peft/            # LoRA / QLoRA / DoRA / IA3
│   ├── train/           # SFT / DPO / ORPO / KTO / reward
│   └── experiments/     # Exp1-Exp9 和补充实验配置
├── src/autodrive/
│   ├── cli.py
│   ├── config.py
│   ├── experiments.py
│   ├── inference.py
│   ├── models/          # ModelAdapter 抽象与各 VLM 适配器
│   ├── data/            # 标签、视觉采样、数据集、偏好数据构造
│   ├── train/           # SFT 与偏好类 RLHF
│   └── eval/            # 严格解析、指标、混淆矩阵、LLM judge
├── scripts/             # AutoDL 启动、实验批跑、汇总脚本
├── docs/                # 报告、结果表、讲稿与交接记录
├── tests/               # CPU 冒烟测试
├── data/.gitkeep        # 本地生成数据目录，占位不提交内容
├── data_rlhf/.gitkeep   # 偏好数据目录，占位不提交内容
└── output/.gitkeep      # 实验输出目录，占位不提交内容
```

`data/`、`data_rlhf/`、`output/`、权重、checkpoint 和日志都被 `.gitignore` 排除。仓库只保留空目录占位，实验产物请在 AutoDL 或本地文件系统保存。

## 安装

```bash
pip install -e .
pip install -e ".[dev]"      # 跑测试
pip install -e ".[quant]"    # QLoRA 4-bit 需要 bitsandbytes
```

AutoDL 上建议先执行环境脚本：

```bash
bash scripts/setup_env.sh
```

数据和模型默认按 AutoDL 路径组织：

```text
/root/autodl-fs/suscape_qa_sharegpt/
/root/autodl-fs/suscape_scenes/
/root/autodl-fs/hf_models/
```

可用环境变量覆盖：

```bash
export AUTODRIVE_SHAREGPT_DIR=/path/to/suscape_qa_sharegpt
export AUTODRIVE_SCENES_DIR=/path/to/suscape_scenes
export AUTODRIVE_MODEL_PATH=/path/to/model
export AUTODRIVE_OUTPUT_DIR=/path/to/output/run_name
```

## 基本用法

所有入口统一为 `autodrive`。

```bash
# 准备数据
autodrive prepare --config configs/experiments/q6_balanced_subset_lora_rank16_2epoch.yaml

# SFT / ORPO / DPO 等训练，算法由 config 里的 train.algo 决定
autodrive train --config configs/experiments/q6_balanced_subset_lora_rank16_2epoch.yaml

# 推理
autodrive infer --config configs/experiments/q6_balanced_subset_lora_rank16_2epoch.yaml

# 评测
autodrive eval --predictions output/.../predictions.json --task q6

# 批量实验
autodrive experiment --config configs/experiments/compare_lora_rank.yaml
```

AutoDL 上推荐通过统一脚本注入数据路径：

```bash
bash scripts/run_autodl.sh train --config configs/experiments/q6_balanced_subset_lora_rank16_2epoch.yaml
bash scripts/run_autodl.sh infer --config configs/experiments/q6_balanced_subset_lora_rank16_2epoch.yaml
bash scripts/run_autodl.sh eval --config configs/experiments/q6_balanced_subset_lora_rank16_2epoch.yaml
```

注意：`scripts/run_autodl.sh` 会追加自己的 `--set` 默认路径。为了避免覆盖顺序造成混乱，正式实验超参尽量写进 YAML 配置文件。

## 实验配置

本仓库覆盖的主要实验维度：

| 实验 | 变量 | 代表配置 |
|---|---|---|
| Exp1 | 模型大小 3B vs 7B | `compare_model_size.yaml` |
| Exp2 | 不同模型 Qwen / Gemma | `compare_zeroshot_vlms.yaml`、`gemma_e4b_*` |
| Exp3 | LoRA rank 16 / 32 / 64 | `compare_lora_rank.yaml` |
| Exp4 | LoRA / DoRA | `compare_lora_dora.yaml` |
| Exp5 | 单前视图 / 6 视角 / 时序帧 | `compare_visual_input.yaml`、`qwen7b_temporal_cot_schema.yaml` |
| Exp6 | 微调 vs zero-shot | `compare_finetune_vs_zeroshot.yaml` |
| Exp7 | 有辅助文本 vs 仅图像 | `compare_text_ablation.yaml` |
| Exp8 | 自然语言标签 vs 结构化标签 | `compare_label_format.yaml` |
| Exp9 | SFT vs ORPO/DPO 偏好优化 | `compare_sft_vs_rlhf.yaml`、`q6_orpo_q7_pref_3b_lora_rank16_1epoch.yaml` |

常用单 run：

```bash
# 最强 SFT baseline
bash scripts/run_autodl.sh train --config configs/experiments/q6_balanced_subset_lora_rank16_2epoch.yaml

# CoT schema
bash scripts/run_autodl.sh train --config configs/experiments/q6_cot_schema_3b_single_lora_rank16_2epoch.yaml

# q7 轨迹偏好 ORPO
bash scripts/run_autodl.sh train --config configs/experiments/q6_orpo_q7_pref_3b_lora_rank16_1epoch.yaml

# Gemma E4B
bash scripts/run_autodl.sh train --config configs/experiments/gemma_e4b_balanced_subset_lora_rank32_2epoch.yaml
```

## 数据与标签

SuScape 数据集包含 1075 个场景，每个场景 6 个相机视角。QA 的 `image` 字段通常指向 front 锚点帧，其余视角由同场景目录重建。

q6 标签分布高度长尾：

| 标签 | 数量 | 占比 |
|---|---:|---:|
| `KEEP, STRAIGHT` | 9752 | 75.5% |
| `STOP, STRAIGHT` | 1434 | 11.1% |
| `KEEP, RIGHT_TURN` | 601 | 4.7% |
| `KEEP, LEFT_TURN` | 560 | 4.3% |
| `DECELERATE, STRAIGHT` | 177 | 1.4% |
| `KEEP, RIGHT_CHANGE` | 122 | 0.9% |
| `KEEP, LEFT_CHANGE` | 116 | 0.9% |
| 其他 | 150 | 1.2% |

视觉输入支持：

- `single`：单前视图。
- `multiview`：6 视角。
- `video`：锚点及之前的时序帧。

时序实验必须遵守无未来帧泄漏：q6 预测未来 3 秒，所以模型输入只能使用锚点及历史帧。q7 未来轨迹只用于离线构造偏好或奖励信号，不能作为策略模型输入。

## 评测

规则评测在 [src/autodrive/eval/metrics.py](src/autodrive/eval/metrics.py)。

```bash
autodrive eval --predictions output/.../predictions.json --task q6
```

输出包括：

- `metrics.json`
- `cm_speed.png`
- `cm_path.png`
- `cm_joint.png`

结果汇总：

```bash
python scripts/summarize_experiments.py --output-root output/experiments
python scripts/rebuild_comparisons.py --output-root output/experiments
```

## 开发说明

ModelAdapter 隔离不同 VLM 的差异。新增模型通常只需要：

1. 在 `src/autodrive/models/` 下实现一个 `ModelAdapter` 子类。
2. 在 `src/autodrive/models/__init__.py` import 触发注册。
3. 添加一份 `configs/models/*.yaml`。
4. 写一个或多个 `configs/experiments/*.yaml` 组合模型、PEFT 和训练算法。

本地 Mac 可跑 CPU 冒烟测试：

```bash
pip install -e ".[dev]"
pytest tests/
```

训练和推理建议在 GPU 机器上跑。4090 24GB 可跑 Qwen2.5-VL-3B LoRA/DoRA；7B、多视角和视频输入更建议 QLoRA 或更大显存。A 系卡若可安装 `flash-attn`，可将配置中的 `model.attn_impl` 设为 `flash_attention_2`。

## 版本库约定

不要提交以下内容：

- 原始数据、预处理数据、偏好数据。
- 模型权重、LoRA adapter、checkpoint。
- 训练日志、wandb/runs、实验输出图表和预测 JSON。
- 临时 Office 文件。

这些内容已由 `.gitignore` 排除。需要保留目录结构时，只提交 `.gitkeep`。
