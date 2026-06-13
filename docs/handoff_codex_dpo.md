# 交接给 Codex:用 q7 轨迹做"结果接地"的轻量 DPO(任务仍是 q6)

## 1. 项目背景(一段话)
课程项目:把通用多模态大模型(VLM)嵌入真实驾驶场景,在 **SuScape** 数据上做行为决策。
核心任务 **q6**:6 视角图像(+可选时序帧)+ 当前速度 + 导航指令 → 输出
`<SPEED PATH PLAN>SPEED, PATH</SPEED PATH PLAN>`,SPEED∈{KEEP,ACCELERATE,DECELERATE,STOP},
PATH∈{STRAIGHT,RIGHT_TURN,LEFT_TURN,RIGHT_CHANGE,LEFT_CHANGE}。代码是一个配置驱动框架
`autodrive`(src/autodrive,统一 CLI:prepare/train/infer/eval/experiment;ModelAdapter 注册表;
PEFT 与算法可插拔)。

## 2. 环境与路径(box,SSH 别名 `dl`)
- 机器:AutoDL,**3× RTX 4090(各 24G)**,CUDA 12.8;python = `/root/miniconda3/bin/python`
  (base 环境:torch 2.8+cu128 / transformers 5.11 / peft 0.19;**已装 lm-format-enforcer**;
  langchain/vllm/openai 未装)。**装包前先确认 trl 是否在,别动 torch/transformers**。
- 代码:`/root/VL_driver`(布局 `src/autodrive/...`);跑命令:`cd /root/VL_driver && PYTHONPATH=src python -m autodrive.cli ...`。
- 数据:`/root/autodl-fs/suscape_qa_sharegpt/`(suscape_NQA_q1..q9.json)、`/root/autodl-fs/suscape_scenes/`(1075 场景×6 相机×~15 帧@1Hz)。
- 模型:`/root/autodl-fs/hf_models/Qwen2.5-VL-7B-Instruct`(7B 已下);3B 用 HF id;gemma 在 `hf_models/gemma-4-E4B-it`。
- 产出:`/root/autodl-fs/VL_driver/output/...`;数据预处理输出到 `/root/autodl-fs/VL_driver/data/<task>/`。

## 3. 关键约定(务必遵守)
- **评测口径**:`eval/metrics.py` 已是严格解析(预测解析不出记 `UNPARSED`,不兜底);**报告头条指标用 macro-F1 + 少数类 recall,不用 joint accuracy**(测试集 75% 是多数类,joint 会骗人)。
- **不均衡处理**:用 `data.balance=balanced_subset`(每类封顶 `samples_per_label`,太稀的按 `min_samples_per_label` 剔除);**全量上采样(upsample)会过度矫正、把多数类带崩,别用**。
- **禁止未来帧泄漏**:q6 预测的是"未来 3 秒",所以**策略输入只能用锚点及之前的帧**;q7 未来轨迹**只能用于离线生成偏好/奖励信号,绝不能作为模型输入**。
- **run_autodl.sh 有坑**:它在 `"$@"` 后追加自己的 `--set`,argparse 取最后一个 → 会**覆盖你命令行传的 `--set`**。所以**把 task/超参写进 config 文件**,别靠命令行 --set 传任务。

## 4. 当前状态(已完成,别重复做)
- 严格评测解析 + macro-F1 + parse_failure_rate(已部署)。
- `balanced_subset` 采样;`q6_reason`(q3 理由⊕q6 决策);`q6_cot_schema`(结构化 CoT JSON)+ 推理端 schema 归一化(`_normalize_schema_prediction`)。
- 已有结论:zero-shot ≈ 多数类基线(macroF1~0.23);balanced_subset 微调把 speed-macroF1 提到 **0.44**(LoRA r16 / DoRA r32),STOP/转弯 recall 0.5~0.9;q6_reason joint 0.762。

## 5. 你的任务:q7→DPO(轻量,任务仍是 q6)
**目标**:用"车实际怎么开"(从 q7 轨迹离线提取)做偏好优化,改善 q6 决策的**校准**(少猜多数类),作为报告里 Exp9(RLHF)的真实实验。

**已验证的事实**(我已在真实数据上跑过,read-only):
- q7 答案是累积 BEV 轨迹,`[x,y]` 列表,0.5s 间隔,x 前向、y 左向;首点≈speed×0.5。
- 从 q7 轨迹确定性推导机动 vs q6 标签一致率:**SPEED 0.80,PATH 0.72,JOINT 0.58**(说明轨迹基本印证了 q6 标注)。我的快阈值**偏敏感**(KEEP→ACCELERATE 误判 1566 条),把加速阈值放宽到 ~1.5× 或要求"持续超速"会更准。

**实现配方(尽量轻量)**:
1. `outcome_extractor`:解析 q7 waypoints → `(speed,path)`。正则 `\[(-?\d+\.?\d*),\s*(-?\d+\.?\d*)\]`;
   速度=相邻 x 差/0.5,和 q6 prompt 里的 `current speed` 比;阈值:total_x<2→STOP,v_late<0.6×→DECEL,>1.5×→ACCEL,否则 KEEP;
   path 看末端横移 y 和航向角(|y|<1.2 且航向<10°→STRAIGHT;航向>15°→转弯;|y|≥1.2→变道;y>0=左)。
2. 偏好数据(按 scene id 对齐 q6/q7):
   - **chosen = q6 标签**(官方标注,已被 q7 印证);
   - **rejected = "KEEP, STRAIGHT"**(当 chosen≠该值时——专打"默认躺平"失败模式);chosen 本就是 KEEP,STRAIGHT 时,rejected 取随机少数机动;
   - **只在 q7 推导↔q6 标签一致的样本上构造对**(高置信过滤);
   - prompt = q6 user 文本,**只含过去帧**(single 或 multiview),输出末尾保留 `<SPEED PATH PLAN>` 以便严格解析。
3. 接入:`data/preference.py`(新增 `build_q6_pref`)+ 现成 `train/rlhf.py`;新增 `configs/experiments/q6_dpo.yaml`(task/balance/算法写在 config 里)。
4. **显存建议**:4090 24G + DPO 需要 **参考模型(2× 显存)**,3B 都可能紧 → **优先用 ORPO(reference-free,更省)** 或 7B 走 QLoRA;先小规模(1~2 epoch、几千条高置信对)验证。
5. 评测:用现成 `eval/metrics.py`,**对比 SFT baseline 看 macro-F1 / 少数类 recall 有没有抬**;别看 joint。

**诚实预期**:DPO/ORPO 主要帮校准,**救不了 ACCELERATE(仅 46 条)这种数据天花板**。

## 6. 分工(防撞车)
- **你(codex)负责**:`outcome_extractor`、`data/preference.py::build_q6_pref`、`train/rlhf.py` 的 DPO/ORPO 落实、`configs/experiments/q6_dpo.yaml`,以及在 box 上跑这版 RLHF。
- **我(Claude)不碰**上述文件,避免冲突;我这边只做文档/报告/PPT 和读 box 上的结果汇总。
- 跑之前在 box 上 `nvidia-smi` 确认显存空闲,避免和其它训练抢卡。
