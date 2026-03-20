#!/usr/bin/env python
"""
Prepare Training Data
=====================
Generate contrastive trajectory pairs from benchmark datasets.

Usage:
    python scripts/prepare_data.py --benchmark all --output-dir data
    python scripts/prepare_data.py --benchmark kairos --num-perturbations 10
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from acm_icl.utils import setup_logging, set_seed


def main():
    parser = argparse.ArgumentParser(description="Prepare ACM-ICL training data")
    parser.add_argument("--benchmark", type=str, default="all",
                        choices=["kairos", "benchform", "agentharm", "all"])
    parser.add_argument("--output-dir", type=str, default="data")
    parser.add_argument("--num-perturbations", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split", type=str, default="train")
    args = parser.parse_args()

    setup_logging()
    set_seed(args.seed)
    logger = logging.getLogger("acm_icl")

    from acm_icl.datasets import KAIROSAdapter, BenchFormAdapter, AgentHarmAdapter
    from acm_icl.trajectory_builder import build_dataset
    from acm_icl.types import BenchmarkName

    benchmarks = (
        ["kairos", "benchform", "agentharm"] if args.benchmark == "all"
        else [args.benchmark]
    )

    adapters = {
        "kairos": (KAIROSAdapter, BenchmarkName.KAIROS),
        "benchform": (BenchFormAdapter, BenchmarkName.BENCHFORM),
        "agentharm": (AgentHarmAdapter, BenchmarkName.AGENTHARM),
    }

    all_pairs = []
    for bench in benchmarks:
        AdapterClass, bench_enum = adapters[bench]
        logger.info("Loading %s dataset...", bench)

        ds = AdapterClass(split=args.split)
        ds.load()
        samples = ds.get_samples()
        logger.info("Loaded %d %s samples", len(samples), bench)

        pairs = build_dataset(
            samples, bench_enum,
            num_perturbations=args.num_perturbations,
            seed=args.seed,
            output_path=Path(args.output_dir) / f"trajectories_{bench}.jsonl",
        )
        all_pairs.extend(pairs)

    # Also create combined train/eval split
    import random
    random.seed(args.seed)
    random.shuffle(all_pairs)
    split_idx = int(0.9 * len(all_pairs))
    train_pairs = all_pairs[:split_idx]
    eval_pairs = all_pairs[split_idx:]

    output_dir = Path(args.output_dir)
    with open(output_dir / "trajectories_train.jsonl", "w") as f:
        for p in train_pairs:
            f.write(p.model_dump_json() + "\n")
    with open(output_dir / "trajectories_eval.jsonl", "w") as f:
        for p in eval_pairs:
            f.write(p.model_dump_json() + "\n")

    logger.info(
        "Total: %d pairs (train=%d, eval=%d)",
        len(all_pairs), len(train_pairs), len(eval_pairs),
    )


if __name__ == "__main__":
    main()
