"""LLM 裁判 —— 用一个外部大模型 API 给自由文本输出打分（主要给 q3 决策解释用）。

为什么只给 q3：q6 是封闭分类（SPEED×PATH），规则解析 + accuracy/F1 更准更省（见 eval/metrics.py）；
q3 是自由文本解释，没有唯一正确答案，才需要 LLM 裁判 + ROUGE 互补。

端点用 OpenAI 兼容协议，所以同一套代码可指向：
- Qwen DashScope（qwen-vl-max / qwen-max），base_url=https://dashscope.aliyuncs.com/compatible-mode/v1
- OpenAI / 其它兼容服务
凭据从环境变量读：JUDGE_API_KEY / JUDGE_BASE_URL / JUDGE_MODEL。
"""

from __future__ import annotations

import os
from dataclasses import dataclass

# 评分维度（1-5）：可按报告需要增减
JUDGE_PROMPT_TEMPLATE = """你是自动驾驶决策解释的评审。给定场景问题、参考解释、模型解释，
请从以下维度各打 1-5 分并给一句理由，最后只输出 JSON。

[问题]
{question}

[参考解释 / ground truth]
{reference}

[模型解释]
{prediction}

评分维度：
- correctness: 模型解释与参考是否一致、有无事实错误
- relevance:   是否切题、是否覆盖关键交通要素
- coherence:   表述是否连贯合理

只输出 JSON：{{"correctness": int, "relevance": int, "coherence": int, "reason": str}}
"""


@dataclass
class JudgeConfig:
    api_key: str
    base_url: str
    model: str

    @classmethod
    def from_env(cls) -> "JudgeConfig":
        return cls(
            api_key=os.environ.get("JUDGE_API_KEY", ""),
            base_url=os.environ.get("JUDGE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
            model=os.environ.get("JUDGE_MODEL", "qwen-max"),
        )


def judge_one(question: str, reference: str, prediction: str, cfg: JudgeConfig) -> dict:
    """调用裁判模型给单条解释打分，返回 {correctness, relevance, coherence, reason}。

    TODO(P3):
      - openai.OpenAI(api_key=cfg.api_key, base_url=cfg.base_url)
      - chat.completions.create(model=cfg.model, messages=[{user: 渲染后的模板}], temperature=0)
      - 解析返回的 JSON；解析失败则记 parse_error 并给 0 分
    """
    raise NotImplementedError("TODO(P3)")


def judge_dataset(predictions_path: str, output_dir: str, cfg: JudgeConfig | None = None) -> dict:
    """对 q3 预测文件逐条打分，汇总平均分 + 写 judge_scores.json。

    TODO(P3):
      - 复用 cfg = cfg or JudgeConfig.from_env()
      - 控制并发 / 速率限制 / 失败重试
      - 汇总三个维度的均值，连同每条明细一起落盘
    """
    raise NotImplementedError("TODO(P3)")
