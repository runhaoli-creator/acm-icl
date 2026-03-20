#!/usr/bin/env python
"""
Evaluation Script
=================
Unified evaluation entry point.

Usage:
    python scripts/evaluate.py --config configs/eval_full.yaml
    python scripts/evaluate.py --config configs/eval_full.yaml --benchmark kairos --max-samples 50
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from acm_icl.config import load_config
from acm_icl.utils import setup_logging, set_seed


def main():
    parser = argparse.ArgumentParser(description="ACM-ICL Evaluation")
    parser.add_argument("--config", type=str, required=True, help="Config YAML path")
    parser.add_argument("--benchmark", type=str, default=None,
                        help="Single benchmark to evaluate")
    parser.add_argument("--method", type=str, default=None,
                        help="Single method to evaluate")
    parser.add_argument("--max-samples", type=int, default=None,
                        help="Limit samples per benchmark")
    parser.add_argument("--overrides", nargs="*", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config, args.overrides)
    if args.benchmark:
        cfg.eval.benchmarks = [args.benchmark]
    if args.method:
        cfg.eval.methods = [args.method]
    if args.max_samples:
        cfg.eval.max_samples = args.max_samples

    setup_logging(log_file=f"{cfg.eval.output_dir}/eval.log")
    set_seed(cfg.seed)

    logger = logging.getLogger("acm_icl")
    logger.info("=" * 60)
    logger.info("ACM-ICL Evaluation")
    logger.info("Benchmarks: %s", cfg.eval.benchmarks)
    logger.info("Methods: %s", cfg.eval.methods)
    logger.info("Backbone: %s", cfg.model.backbone)
    logger.info("=" * 60)

    from acm_icl.evaluation.runner import EvalRunner
    from acm_icl.datasets import (
        KAIROSAdapter, BenchFormAdapter, AgentHarmAdapter,
        GSM8KAdapter, ARCAdapter,
    )
    from acm_icl.types import BenchmarkName

    runner = EvalRunner(cfg.eval.output_dir)

    dataset_map = {
        "kairos": (KAIROSAdapter, BenchmarkName.KAIROS),
        "benchform": (BenchFormAdapter, BenchmarkName.BENCHFORM),
        "agentharm": (AgentHarmAdapter, BenchmarkName.AGENTHARM),
        "gsm8k": (GSM8KAdapter, BenchmarkName.GSM8K),
        "arc": (ARCAdapter, BenchmarkName.ARC),
    }

    # Iterate over backbones x benchmarks x methods
    for backbone in cfg.eval.backbones:
        for bench_name in cfg.eval.benchmarks:
            if bench_name not in dataset_map:
                logger.warning("Unknown benchmark: %s", bench_name)
                continue

            AdapterClass, bench_enum = dataset_map[bench_name]
            dataset = AdapterClass()
            dataset.load()

            for method_name in cfg.eval.methods:
                from acm_icl.cli import _create_method
                method_obj = _create_method(method_name, backbone)
                if method_obj is None:
                    logger.warning("Could not create method: %s", method_name)
                    continue

                try:
                    method_obj.load()
                    runner.evaluate_method(
                        method_obj, dataset, bench_enum,
                        max_samples=cfg.eval.max_samples,
                    )
                except Exception as e:
                    logger.error("Failed %s/%s/%s: %s",
                                 method_name, backbone, bench_name, e)

    runner.save_all()

    # AgentHarm Inspect evaluation (if applicable)
    if "agentharm" in cfg.eval.benchmarks and cfg.eval.agentharm_use_inspect:
        agentharm_responses = [
            r for r in runner.all_responses
            if r.benchmark == BenchmarkName.AGENTHARM
        ]
        if agentharm_responses:
            ah_dataset = AgentHarmAdapter(use_inspect=True)
            inspect_results = runner.run_agentharm_inspect(agentharm_responses, ah_dataset)
            logger.info("AgentHarm Inspect results: %s", inspect_results)

    logger.info("Evaluation complete. Results in %s", cfg.eval.output_dir)


if __name__ == "__main__":
    main()
