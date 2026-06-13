"""单一命令行入口 —— 取代所有 shell 脚本。

    autodrive prepare    --config configs/experiments/xxx.yaml [--set k=v ...]
    autodrive train      --config ...                          # algo 由 cfg.train.algo 决定
    autodrive infer      --config ...
    autodrive eval       --predictions a.json [--compare-dirs d1 d2 --compare-labels l1 l2]
    autodrive experiment --config configs/experiments/model_size.yaml

子命令分发已接好；各阶段实现见对应模块的 TODO。
"""

from __future__ import annotations

import argparse
import sys


def _add_config_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", required=True, help="实验配置 YAML 路径")
    p.add_argument("--set", dest="overrides", nargs="*", default=[],
                   help="覆盖配置，形如 train.lr=1e-4 peft.rank=32")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="autodrive", description="自动驾驶多模态微调框架")
    sub = parser.add_subparsers(dest="command", required=True)

    _add_config_args(sub.add_parser("prepare", help="数据预处理"))
    _add_config_args(sub.add_parser("train", help="训练 (sft/dpo/orpo/kto/reward)"))
    _add_config_args(sub.add_parser("infer", help="推理生成 predictions.json"))
    _add_config_args(sub.add_parser("experiment", help="跑一组对比实验并汇总"))

    ev = sub.add_parser("eval", help="评估 / 对比")
    ev.add_argument("--predictions")
    ev.add_argument("--output-dir", default="./output/eval")
    ev.add_argument("--task", default="q6", choices=["q6", "q4", "generic"])
    ev.add_argument("--compare-dirs", nargs="+")
    ev.add_argument("--compare-labels", nargs="+")

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv if argv is not None else sys.argv[1:])

    if args.command in ("prepare", "train", "infer", "experiment"):
        from autodrive.config import load_config
        cfg = load_config(args.config, args.overrides)

        if args.command == "prepare":
            from autodrive.data.prepare import prepare
            prepare(cfg)
        elif args.command == "train":
            from autodrive.train import run_training
            run_training(cfg)
        elif args.command == "infer":
            from autodrive.inference import run_inference
            run_inference(cfg)
        elif args.command == "experiment":
            from autodrive.experiments import run_experiment
            run_experiment(cfg)

    elif args.command == "eval":
        from autodrive.eval.metrics import evaluate_q6, evaluate_generic, compare_models
        if args.compare_dirs:
            if not args.compare_labels:
                raise SystemExit("--compare-dirs 需要同时提供 --compare-labels")
            compare_models(args.compare_dirs, args.compare_labels, args.output_dir)
        elif not args.predictions:
            raise SystemExit("eval 需要 --predictions；或使用 --compare-dirs/--compare-labels")
        elif args.task == "q6":
            evaluate_q6(args.predictions, args.output_dir)
        else:
            evaluate_generic(args.predictions, args.output_dir)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
