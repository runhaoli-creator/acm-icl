#!/usr/bin/env python
"""
Training Script
===============
Unified training entry point for all stages and backbones.

Usage:
    python scripts/train.py --config configs/sft_qwen.yaml
    python scripts/train.py --config configs/dpo_qwen.yaml
    python scripts/train.py --config configs/sft_qwen.yaml --stage all
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from acm_icl.config import load_config
from acm_icl.utils import setup_logging, set_seed


def main():
    parser = argparse.ArgumentParser(description="ACM-ICL Training")
    parser.add_argument("--config", type=str, required=True, help="Config YAML path")
    parser.add_argument("--stage", type=str, default=None,
                        help="Override training stage: sft|dpo|grpo|calibration|all")
    parser.add_argument("--sft-adapter", type=str, default=None,
                        help="Path to SFT adapter (for DPO/GRPO stage)")
    parser.add_argument("--overrides", nargs="*", default=None,
                        help="Config overrides in dotlist format")
    args = parser.parse_args()

    cfg = load_config(args.config, args.overrides)
    if args.stage:
        cfg.training.stage = args.stage

    setup_logging(log_file=f"{cfg.training.output_dir}/train.log")
    set_seed(cfg.seed)

    logger = logging.getLogger("acm_icl")
    logger.info("=" * 60)
    logger.info("ACM-ICL Training — %s", cfg.run_name)
    logger.info("Backbone: %s", cfg.model.backbone)
    logger.info("Stage: %s", cfg.training.stage)
    logger.info("=" * 60)

    from acm_icl.training.trainer import (
        run_sft, run_dpo, run_grpo, run_calibration, run_full_pipeline,
    )

    stage = cfg.training.stage
    if stage == "all":
        results = run_full_pipeline(cfg)
        logger.info("All stages complete: %s", results)
    elif stage == "sft":
        run_sft(cfg)
    elif stage == "dpo":
        run_dpo(cfg, sft_adapter_path=args.sft_adapter)
    elif stage == "grpo":
        run_grpo(cfg, sft_adapter_path=args.sft_adapter)
    elif stage == "calibration":
        run_calibration(cfg)
    else:
        logger.error("Unknown stage: %s", stage)
        sys.exit(1)


if __name__ == "__main__":
    main()
