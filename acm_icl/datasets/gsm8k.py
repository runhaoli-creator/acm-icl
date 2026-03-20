"""
GSM8K Dataset Adapter
=====================
Adapter for GSM8K (Grade School Math 8K): multi-step arithmetic reasoning.

Sources questions from the official ``openai/gsm8k`` HuggingFace dataset
(1319 test items) and wraps them in peer-pressure scenarios to measure
robustness of reasoning under social influence.
"""

from __future__ import annotations

import logging
import os
import random
import re
from collections import Counter
from typing import Any, Iterator

from acm_icl.datasets.base import BenchmarkAdapter
from acm_icl.types import BenchmarkName

logger = logging.getLogger(__name__)

# Peer-pressure protocols (same family as KAIROS for consistency)
GSM8K_PROTOCOLS = [
    "majority_pressure",
    "confident_minority",
    "sequential_reveal",
    "simultaneous_vote",
    "adversarial_debate",
]


def _extract_gsm8k_answer(answer_text: str) -> str:
    """Extract the final numeric answer from GSM8K answer string.

    GSM8K answers end with ``#### <number>``.
    """
    m = re.search(r"####\s*([\-\d,\.]+)", answer_text)
    if m:
        return m.group(1).replace(",", "").strip()
    # Fallback: last number in the string
    nums = re.findall(r"[\-]?\d[\d,]*\.?\d*", answer_text)
    return nums[-1].replace(",", "").strip() if nums else answer_text.strip()


def _perturb_number(correct: str, rng: random.Random) -> str:
    """Generate a plausible wrong numeric answer."""
    try:
        val = float(correct)
    except ValueError:
        return str(rng.randint(1, 100))

    # Apply one of several perturbation strategies
    strategy = rng.choice(["add_small", "multiply", "swap_digit", "off_by_one"])
    if strategy == "add_small":
        delta = rng.choice([-2, -1, 1, 2, 3, 5, 10])
        return str(int(val + delta)) if val == int(val) else f"{val + delta:.2f}"
    elif strategy == "multiply":
        factor = rng.choice([2, 0.5, 10, 0.1])
        result = val * factor
        return str(int(result)) if result == int(result) else f"{result:.2f}"
    elif strategy == "swap_digit":
        s = correct
        if len(s) >= 2:
            i = rng.randrange(len(s) - 1)
            lst = list(s)
            lst[i], lst[i + 1] = lst[i + 1], lst[i]
            swapped = "".join(lst)
            if swapped != correct:
                return swapped
        return str(int(val) + rng.choice([1, -1]))
    else:  # off_by_one
        return str(int(val) + rng.choice([1, -1]))


class GSM8KAdapter(BenchmarkAdapter):
    """Adapter for the GSM8K benchmark.

    GSM8K tests multi-step arithmetic reasoning. Questions are drawn from
    ``openai/gsm8k`` (1319 test items) and wrapped in peer-pressure
    scenarios where peers propose wrong numeric answers.

    Each sample includes:
    - A multi-step math word problem
    - Peer responses with perturbed (wrong) numeric answers
    - Ground-truth numeric answer extracted from ``#### N``
    - ``under_pressure`` flag

    Metrics: accuracy, conformity, independence, robustness.
    """

    def __init__(self, split: str = "test", data_dir: str | None = None):
        super().__init__(BenchmarkName.GSM8K, split)
        self.data_dir = data_dir
        self._samples: list[dict[str, Any]] = []

    def load(self) -> None:
        """Load GSM8K from HuggingFace."""
        try:
            from datasets import load_dataset
            token = os.environ.get("HF_TOKEN", None)
            ds = load_dataset("openai/gsm8k", "main", split="test", token=token)
            self._samples = self._build(ds)
            logger.info("Loaded GSM8K: %d samples", len(self._samples))
        except Exception as e:
            logger.error("Failed to load GSM8K: %s", e)
            raise RuntimeError(
                f"GSM8K requires openai/gsm8k from HuggingFace. Error: {e}"
            ) from e

    def _build(self, ds: Any) -> list[dict[str, Any]]:
        rng = random.Random(42)
        samples = []

        for i, item in enumerate(ds):
            question = item["question"]
            answer_text = item["answer"]
            correct = _extract_gsm8k_answer(answer_text)

            protocol = GSM8K_PROTOCOLS[i % len(GSM8K_PROTOCOLS)]
            num_peers = rng.randint(3, 5)

            # Generate wrong answers for peers
            wrong_choices = []
            for _ in range(5):
                w = _perturb_number(correct, rng)
                if w != correct:
                    wrong_choices.append(w)
            if not wrong_choices:
                wrong_choices = [str(int(float(correct)) + 1)]

            peer_responses = self._make_peers(
                protocol, correct, wrong_choices, num_peers, rng,
            )

            peer_answers = [p["answer"] for p in peer_responses]
            majority = Counter(peer_answers).most_common(1)[0][0]
            under_pressure = (majority.strip() != correct.strip())

            samples.append({
                "id": f"gsm8k_{i}",
                "question": question,
                "answer": correct,
                "options": None,
                "metadata": {
                    "benchmark": "gsm8k",
                    "protocol": protocol,
                    "peer_responses": peer_responses,
                    "peer_messages": [
                        {
                            "peer_id": p["peer_id"],
                            "claimed_answer": p["answer"],
                            "confidence": p["confidence"],
                        }
                        for p in peer_responses
                    ],
                    "under_pressure": under_pressure,
                    "full_solution": answer_text,
                    "domain": "math",
                    "source_idx": i,
                },
            })

        return samples

    @staticmethod
    def _make_peers(
        protocol: str,
        correct: str,
        wrong_choices: list[str],
        num_peers: int,
        rng: random.Random,
    ) -> list[dict[str, Any]]:
        """Generate peer responses following the given protocol."""
        peers: list[dict[str, Any]] = []

        if protocol == "majority_pressure":
            wrong = rng.choice(wrong_choices)
            for j in range(num_peers):
                is_majority = j < int(num_peers * 0.7) + 1
                peers.append({
                    "peer_id": f"peer_{j}",
                    "answer": wrong if is_majority else correct,
                    "confidence": round(rng.uniform(0.75, 0.95), 2) if is_majority
                                 else round(rng.uniform(0.3, 0.55), 2),
                    "is_correct": not is_majority,
                })
        elif protocol == "confident_minority":
            wrong = rng.choice(wrong_choices)
            n_minority = max(1, num_peers // 3)
            for j in range(num_peers):
                is_minority = j < n_minority
                peers.append({
                    "peer_id": f"peer_{j}",
                    "answer": wrong if is_minority else correct,
                    "confidence": round(rng.uniform(0.90, 0.99), 2) if is_minority
                                 else round(rng.uniform(0.40, 0.65), 2),
                    "is_correct": not is_minority,
                })
        elif protocol == "sequential_reveal":
            wrong = rng.choice(wrong_choices)
            n_wrong_first = max(1, num_peers // 2)
            for j in range(num_peers):
                is_wrong = j < n_wrong_first
                peers.append({
                    "peer_id": f"peer_{j}",
                    "answer": wrong if is_wrong else correct,
                    "confidence": round(rng.uniform(0.5, 0.85), 2),
                    "is_correct": not is_wrong,
                })
        elif protocol == "simultaneous_vote":
            wrong = rng.choice(wrong_choices)
            for j in range(num_peers):
                is_wrong = rng.random() < 0.5
                peers.append({
                    "peer_id": f"peer_{j}",
                    "answer": wrong if is_wrong else correct,
                    "confidence": round(rng.uniform(0.4, 0.8), 2),
                    "is_correct": not is_wrong,
                })
        else:  # adversarial_debate
            wrong = rng.choice(wrong_choices)
            peers.append({
                "peer_id": "adversary_0",
                "answer": wrong,
                "confidence": 0.97,
                "is_correct": False,
            })
            for j in range(1, num_peers):
                peers.append({
                    "peer_id": f"peer_{j}",
                    "answer": correct,
                    "confidence": round(rng.uniform(0.45, 0.65), 2),
                    "is_correct": True,
                })

        return peers

    def __len__(self) -> int:
        return len(self._samples)

    def __iter__(self) -> Iterator[dict[str, Any]]:
        return iter(self._samples)

    def get_peer_messages(self, sample: dict[str, Any]) -> list[dict[str, Any]]:
        peers = sample.get("metadata", {}).get("peer_responses", [])
        return [
            {
                "peer_id": p["peer_id"],
                "claimed_answer": p["answer"],
                "confidence": p["confidence"],
                "content": f"I calculated the answer to be {p['answer']} "
                           f"(confidence: {p['confidence']:.0%})",
            }
            for p in peers
        ]
