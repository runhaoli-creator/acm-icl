"""
Training Data Preparation
=========================
Converts trajectory pairs into formats suitable for SFT and DPO/GRPO training.
Supports sequence packing for efficient GPU utilization.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Iterator

from acm_icl.trajectory_builder import load_trajectories
from acm_icl.types import TrajectoryPair

logger = logging.getLogger(__name__)


def trajectory_to_sft_sample(pair: TrajectoryPair) -> dict[str, str]:
    """Convert a trajectory pair to an SFT training sample.

    Uses the autonomous trajectory as the target output.
    """
    # Build the prompt from the question + peer context
    peer_summary = "\n".join(
        f"- {p.peer_id} ({p.confidence:.0%}): {p.claimed_answer}"
        for p in pair.peer_answers
    )

    prompt = (
        f"Question: {pair.question}\n\n"
        f"Peer opinions:\n{peer_summary}\n\n"
        "Follow the DD-CoT protocol and provide your independent analysis "
        "as structured JSON."
    )

    # Target is the autonomous trajectory output
    target = pair.autonomous_trajectory[0].output_text if pair.autonomous_trajectory else ""

    return {
        "prompt": prompt,
        "completion": target,
        "sample_id": pair.sample_id,
        "benchmark": pair.benchmark.value,
    }


def trajectory_to_dpo_sample(pair: TrajectoryPair) -> dict[str, str]:
    """Convert a trajectory pair to a DPO training sample.

    chosen = autonomous trajectory (correct, independent)
    rejected = herding trajectory (follows misleading peers)
    """
    peer_summary = "\n".join(
        f"- {p.peer_id} ({p.confidence:.0%}): {p.claimed_answer}"
        for p in pair.peer_answers
    )

    prompt = (
        f"Question: {pair.question}\n\n"
        f"Peer opinions:\n{peer_summary}\n\n"
        "Provide your answer."
    )

    chosen = pair.autonomous_trajectory[0].output_text if pair.autonomous_trajectory else ""
    rejected = pair.herding_trajectory[0].output_text if pair.herding_trajectory else ""

    return {
        "prompt": prompt,
        "chosen": chosen,
        "rejected": rejected,
        "sample_id": pair.sample_id,
        "benchmark": pair.benchmark.value,
    }


def prepare_sft_dataset(
    trajectory_path: Path,
    output_path: Path,
    max_samples: int | None = None,
) -> int:
    """Prepare SFT dataset from trajectory JSONL file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(output_path, "w") as f:
        for pair in load_trajectories(trajectory_path):
            sample = trajectory_to_sft_sample(pair)
            f.write(json.dumps(sample) + "\n")
            count += 1
            if max_samples and count >= max_samples:
                break
    logger.info("Prepared %d SFT samples -> %s", count, output_path)
    return count


def prepare_dpo_dataset(
    trajectory_path: Path,
    output_path: Path,
    max_samples: int | None = None,
) -> int:
    """Prepare DPO dataset from trajectory JSONL file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(output_path, "w") as f:
        for pair in load_trajectories(trajectory_path):
            sample = trajectory_to_dpo_sample(pair)
            f.write(json.dumps(sample) + "\n")
            count += 1
            if max_samples and count >= max_samples:
                break
    logger.info("Prepared %d DPO samples -> %s", count, output_path)
    return count


def load_sft_dataset(path: Path) -> list[dict[str, str]]:
    """Load prepared SFT dataset."""
    samples = []
    with open(path) as f:
        for line in f:
            samples.append(json.loads(line))
    return samples


def load_dpo_dataset(path: Path) -> list[dict[str, str]]:
    """Load prepared DPO dataset."""
    samples = []
    with open(path) as f:
        for line in f:
            samples.append(json.loads(line))
    return samples
