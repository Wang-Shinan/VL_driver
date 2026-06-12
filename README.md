# 自动驾驶序列理解的多模态微调框架

基于 SuScape QA 数据集的自动驾驶行为决策微调框架。核心理念：**模型 × PEFT 方法 ×
训练算法（SFT / RLHF）全部可插拔**，由 YAML 配置自由组合，做系统性对比实验。

> 重构进行中：架构骨架已就位（注册表 + 配置系统 + ModelAdapter + 统一 CLI），
> 各阶段实现状态见下方「实现进度」。旧实现暂存于 `legacy/`，迁移完成后删除。

## 架构

```
AILM/
├── pyproject.toml            # pip install -e . ；提供 `autodrive` 命令
├── configs/                  # YAML 配置，取代旧的一堆 shell 脚本
│   ├── base.yaml             # 全局默认
│   ├── models/               # 每个 VLM 一份（qwen / deepseek / gemma3n / kimi）
│   ├── peft/                 # lora / qlora / dora / ia3
│   ├── train/                # sft / dpo / orpo / kto / reward
│   └── experiments/          # 组合 model×peft×algo 的对比实验
├── src/autodrive/
│   ├── registry.py           # 通用注册表（可插拔的基础）
│   ├── config.py             # OmegaConf 多文件合并 + CLI override
│   ├── models/               # ModelAdapter 抽象 + 各 VLM 适配器（架构核心）
│   ├── peft_methods.py       # build_peft_config(): lora/qlora/dora/ia3
│   ├── data/                 # labels(唯一一份) / tasks / prepare / dataset / collator / preference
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

每个 VLM 的全部差异（模型类、processor、message 构造、vision-info 提取、LoRA target、
loss-mask marker、设备/量化加载）封装进一个 `ModelAdapter` 子类。训练/推理/评估只依赖抽象基类，
所以**新增模型 = 加一个适配器 + 一份 YAML，核心代码零改动**。

新增模型三步：
1. 在 `src/autodrive/models/` 新建 `xxx.py`，实现 `XxxAdapter(ModelAdapter)` 并 `@MODELS.register("xxx")`
2. 在 `src/autodrive/models/__init__.py` import 该模块（触发注册）
3. 加一份 `configs/models/xxx.yaml`

> DeepSeek-VL / Gemma 3n E4B / Kimi-VL 已留好带 TODO 的适配器骨架与占位 config，下载权重后填实即可。

## 安装

```bash
pip install -e .            # 基础依赖
pip install -e ".[quant]"   # 需要 QLoRA(4-bit) 时
```

## 用法（统一 CLI）

```bash
# 数据预处理
autodrive prepare --config configs/experiments/qwen7b_lora_sft.yaml

# 训练（算法由配置里的 train.algo 决定：sft/dpo/orpo/kto/reward）
autodrive train --config configs/experiments/qwen7b_lora_sft.yaml

# 临时覆盖任意配置项
autodrive train --config configs/experiments/qwen7b_lora_sft.yaml --set peft.rank=64 train.lr=1e-4

# 推理 + 评估
autodrive infer --config configs/experiments/qwen7b_lora_sft.yaml
autodrive eval  --predictions output/.../predictions.json --task q6

# 跑一整组对比实验（自动汇总对比表 + 图）
autodrive experiment --config configs/experiments/compare_peft_methods.yaml

# AutoDL 上：
bash scripts/run_autodl.sh train --config configs/experiments/qwen7b_lora_sft.yaml
```

配置合并顺序：`base.yaml` ← `models/*` ← `peft/*` ← `train/*` ← `--set k=v`。

## 任务

- **q6（核心）**：6 视角 + 速度 + 导航 → SPEED（KEEP/ACCELERATE/DECELERATE/STOP）+
  PATH（STRAIGHT/RIGHT_TURN/LEFT_TURN/RIGHT_CHANGE/LEFT_CHANGE）
- q6_simple：仅输出结构化标签；q3：决策解释；q4：交通灯识别

## 对比实验维度

模型大小（3B/7B/…）· PEFT 方法（LoRA/QLoRA/DoRA/IA³）· LoRA 秩 · 视角数 ·
标签格式（自然语言/结构化）· 训练算法（SFT vs DPO/ORPO/KTO）。

## 实现进度

| 阶段 | 内容 | 状态 |
|------|------|------|
| P0 | 包脚手架 / registry / 配置骨架 | ✅ 骨架就位 |
| P1 | ModelAdapter + Qwen 适配器 + config 合并 | ⏳ TODO |
| P2 | 数据管道 + 统一 SFT + PEFT 注册表 | ⏳ TODO |
| P3 | 推理 + 评估 + CLI 接通 | ⏳ TODO |
| P4 | RLHF（DPO/ORPO/KTO + reward） | ⏳ TODO |
| P5 | 配置化收敛 + experiment 运行器 | ⏳ TODO |
| P6 | DeepSeek/Gemma3n/Kimi 适配器实现 | ⏳ TODO |

## 本地冒烟（Mac，无需 GPU）

```bash
pip install -e ".[dev]"
pytest tests/
```
