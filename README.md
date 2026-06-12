# 自动驾驶序列理解的多模态微调框架

基于 SuScape 数据集的自动驾驶**视频序列**行为理解与多模态微调实验框架。
核心理念：**模型 × PEFT 方法 × 训练算法（SFT / RLHF）全部可插拔**，由 YAML 配置自由组合，
做系统性对比实验。

> 课程作业定位：中等难度的「图像/视频 + 辅助文本 → 行为分析」微调实验，重点是
> **对比不同开源模型 / 不同微调设置在微调后的效果差异**，并分析视频理解任务的常见错误来源。
>
> 重构进行中：架构骨架已就位（注册表 + 配置系统 + ModelAdapter + 统一 CLI）。
> 旧实现暂存于 `legacy/`，迁移完成后删除。实现状态见下方「实现进度」。

## 架构

```
AILM/
├── pyproject.toml            # pip install -e . ；提供 `autodrive` 命令
├── configs/                  # YAML 配置，取代旧的一堆 shell 脚本
│   ├── base.yaml             # 全局默认
│   ├── models/               # 每个 VLM 一份（qwen / deepseek / gemma3n / kimi / ...）
│   ├── peft/                 # lora / qlora / dora / ia3
│   ├── train/                # sft / dpo / orpo / kto / reward
│   └── experiments/          # 组合 model×peft×algo 的对比实验
├── src/autodrive/
│   ├── registry.py           # 通用注册表（可插拔的基础）
│   ├── config.py             # OmegaConf 多文件合并 + CLI override
│   ├── models/               # ModelAdapter 抽象 + 各 VLM 适配器（架构核心）
│   ├── peft_methods.py       # build_peft_config(): lora/qlora/dora/ia3
│   ├── data/                 # labels(唯一一份) / tasks / 视觉采样 / dataset / collator / preference
│   ├── train/                # runner 分发 → sft / rlhf / reward
│   ├── inference.py          # 走 ModelAdapter 的推理
│   ├── eval/                 # metrics + plots
│   ├── experiments.py        # 对比实验运行器
│   └── cli.py                # 单一入口 autodrive {prepare,train,infer,eval,experiment}
├── scripts/
│   ├── run_autodl.sh         # AutoDL 统一入口（环境准备后转调 autodrive）
│   ├── setup_env.sh
│   └── compress_suscape.py
├── tests/                    # CPU 冒烟测试
└── legacy/                   # 旧脚本（迁移参考，完成后删除）
```

### 可插拔的关键：ModelAdapter

每个 VLM 的全部差异（模型类、processor、message 构造、视觉信息提取、LoRA target、
loss-mask marker、设备/量化加载）封装进一个 `ModelAdapter` 子类。训练/推理/评估只依赖抽象基类，
所以**新增模型 = 加一个适配器 + 一份 YAML，核心代码零改动**。

新增模型三步：
1. 在 `src/autodrive/models/` 新建 `xxx.py`，实现 `XxxAdapter(ModelAdapter)` 并 `@MODELS.register("xxx")`
2. 在 `src/autodrive/models/__init__.py` import 该模块（触发注册）
3. 加一份 `configs/models/xxx.yaml`

> DeepSeek-VL / Gemma 3n E4B / Kimi-VL 已留好带 TODO 的适配器骨架与占位 config，下载权重后填实即可。

## 任务说明

### 核心任务：q6 —— 速度 + 路径决策预测

**输入**：6 视角摄像头图像（或时序帧序列）+ 当前速度 + 导航指令
**输出**：SPEED + PATH 决策

- SPEED：KEEP / ACCELERATE / DECELERATE / STOP
- PATH：STRAIGHT / RIGHT_TURN / LEFT_TURN / RIGHT_CHANGE / LEFT_CHANGE

**标签分布**（12,912 条，类别高度不均衡 → 训练需关注少数类）：

| 标签 | 数量 | 占比 |
|------|------|------|
| KEEP, STRAIGHT | 9,752 | 75.5% |
| STOP, STRAIGHT | 1,434 | 11.1% |
| KEEP, RIGHT_TURN | 601 | 4.7% |
| KEEP, LEFT_TURN | 560 | 4.3% |
| DECELERATE, STRAIGHT | 177 | 1.4% |
| KEEP, RIGHT_CHANGE | 122 | 0.9% |
| KEEP, LEFT_CHANGE | 116 | 0.9% |
| 其他 | 150 | 1.2% |

### 辅助任务
- q3：决策解释（多视角 → 自然语言解释）
- q4：交通灯识别（前视图 → Red/Green/Yellow/None）
- 数据集中实际还包含 q1/q2/q5/q7/q8/q9（+q5_front），可按需在 `data/tasks.py` 登记扩展。

## 数据集（SuScape）

- **1075 个场景**，每场景 6 相机（front / front_left / front_right / rear / rear_left / rear_right）。
- 每相机约 **15 帧 @1Hz**（时间戳间隔 1s）→ 天然支持**视频序列 / 抽帧**：在 QA 锚点帧附近取一个时间窗即一段 clip。
- QA 的 `image` 字段只存 **front 锚点帧**路径，其余 5 视角由同场景兄弟目录重建。
- 原始路径是相对的 `../../suscape_scenes/...`，需 `data.fix_paths: true` 转绝对路径。

AutoDL 上的实际位置（见 `configs/` 里的 autodl 覆盖）：
- 数据：`/root/autodl-fs/suscape_qa_sharegpt/`、`/root/autodl-fs/suscape_scenes/`
- 模型：`/root/autodl-fs/hf_models/Qwen2.5-VL-7B-Instruct`（已下载）

## 安装

```bash
pip install -e .            # 基础依赖
pip install -e ".[quant]"   # 需要 QLoRA(4-bit) 时
```

## 用法（统一 CLI）

配置合并顺序：`base.yaml` ← `models/*` ← `peft/*` ← `train/*` ← `--set k=v`。

```bash
# 1. 数据预处理（抽帧 / 清洗 / 划分）
autodrive prepare --config configs/experiments/qwen7b_lora_sft.yaml

# 2. 训练（算法由配置里的 train.algo 决定：sft / dpo / orpo / kto / reward）
autodrive train --config configs/experiments/qwen7b_lora_sft.yaml
# 临时覆盖任意配置项：
autodrive train --config configs/experiments/qwen7b_lora_sft.yaml --set peft.rank=64 train.lr=1e-4

# 3. 推理（微调模型 / zero-shot 基线）
autodrive infer --config configs/experiments/qwen7b_lora_sft.yaml

# 4. 评估 + 对比
autodrive eval --predictions output/.../predictions.json --task q6
autodrive eval --compare-dirs output/eval/finetuned output/eval/baseline \
               --compare-labels "LoRA Fine-tuned" "Zero-shot Baseline" \
               --output-dir output/eval/comparison

# 5. 跑一整组对比实验（自动汇总对比表 + 图）
autodrive experiment --config configs/experiments/compare_peft_methods.yaml

# AutoDL 上：
bash scripts/run_autodl.sh train --config configs/experiments/qwen7b_lora_sft.yaml
```

## 对比实验设计

作业要求至少完成一种对比；本框架两者都支持：
- **Scheme A**：同一模型微调前后（zero-shot 基线 vs LoRA 微调）→ `configs/experiments` 里的 finetune-vs-zeroshot
- **Scheme B**：不同模型微调后对比 → 切换 `configs/models/*`

可扫的实验维度：

| 实验 | 变量 | 说明 |
|------|------|------|
| Exp1 | 模型大小 | 3B vs 7B（Scheme B 的一种） |
| Exp2 | 不同模型 | Qwen2.5-VL / DeepSeek-VL / Gemma 3n / Kimi-VL（Scheme B） |
| Exp3 | LoRA 秩 | rank = 16 / 32 / 64 |
| Exp4 | PEFT 方法 | LoRA / QLoRA / DoRA / IA³ |
| Exp5 | 视觉输入 | 单前视图 / 6 视角 / 时序帧序列(video) |
| Exp6 | 微调 vs 不微调 | LoRA vs Zero-shot（Scheme A） |
| Exp7 | 有无文本 | 有辅助文本 vs 仅图像 |
| Exp8 | 标签格式 | 自然语言 vs 结构化标签（q6 vs q6_simple） |
| Exp9 | 训练算法 | SFT vs DPO / ORPO / KTO（偏好类 RLHF） |

## 显存参考

| 配置 | 显存需求 |
|------|---------|
| Qwen2.5-VL-3B + LoRA (rank=64, 6视角) | ~18GB |
| Qwen2.5-VL-7B + LoRA (rank=64, 6视角) | ~35GB |
| Qwen2.5-VL-7B + LoRA (rank=32, 6视角) | ~30GB |
| Qwen2.5-VL-7B + LoRA (rank=64, 单视角) | ~25GB |
| Qwen2.5-VL-7B + QLoRA (rank=64, 6视角) | ~20GB |

## 实现进度

| 阶段 | 内容 | 状态 |
|------|------|------|
| P0 | 包脚手架 / registry / 配置骨架 | ✅ 骨架就位 |
| P1 | ModelAdapter + Qwen 适配器 + config 合并 | ⏳ TODO |
| P2 | 数据管道（含抽帧）+ 统一 SFT + PEFT 注册表 | ⏳ TODO |
| P3 | 推理 + 评估 + CLI 接通 | ⏳ TODO |
| P4 | RLHF（DPO/ORPO/KTO + reward） | ⏳ TODO |
| P5 | 配置化收敛 + experiment 运行器 | ⏳ TODO |
| P6 | DeepSeek/Gemma3n/Kimi 适配器实现 | ⏳ TODO |

## 常见问题

### Q：显存不够怎么办？
1. 减小 `peft.rank`（64 → 32 → 16）
2. 改用 3B 模型（`configs/models/qwen2_5_vl_3b.yaml`）
3. 启用 QLoRA（4-bit）：`--config ... peft/qlora` 或 `--set peft.method=qlora`
4. 减少视觉输入（6 视角 → 仅前视图；或减少采样帧数）
5. 减小 `model.max_pixels`

### Q：训练速度太慢？
1. 安装 flash-attention：`pip install flash-attn`，并设 `model.attn_impl=flash_attention_2`
2. 开 `train.gradient_checkpointing=true`
3. 增大 `train.grad_accum`、减小 `train.batch_size`

### Q：如何在 Mac 上测试流程？
Mac 没有 CUDA，无法正式训练。可以：
1. `pip install -e ".[dev]" && pytest tests/` 跑 CPU 冒烟（配置/注册表/标签/数据管道）
2. 正式训练在 AutoDL 等云 GPU 上跑（见 `scripts/run_autodl.sh`）

## 本地冒烟（Mac，无需 GPU）

```bash
pip install -e ".[dev]"
pytest tests/
```
