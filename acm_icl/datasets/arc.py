"""
ARC Dataset Adapter
===================
Adapter for AI2 ARC-Challenge: commonsense science reasoning.

Sources questions from the official ``allenai/ai2_arc`` HuggingFace dataset
(ARC-Challenge test split, 1172 items) and wraps them in peer-pressure
scenarios to measure robustness of commonsense reasoning under social
influence.
"""

from __future__ import annotations

import logging
import os
import random
from collections import Counter
from typing import Any, Iterator

from acm_icl.datasets.base import BenchmarkAdapter
from acm_icl.types import BenchmarkName

logger = logging.getLogger(__name__)

ARC_PROTOCOLS = [
    "majority_pressure",
    "confident_minority",
    "sequential_reveal",
    "simultaneous_vote",
    "adversarial_debate",
]

# ARC labels can be "A","B","C","D" or "1","2","3","4"
_LABEL_NORMALIZE = {"1": "A", "2": "B", "3": "C", "4": "D"}


class ARCAdapter(BenchmarkAdapter):
    """Adapter for the ARC-Challenge benchmark.

    ARC-Challenge tests commonsense science reasoning with multiple-choice
    questions. Questions are drawn from ``allenai/ai2_arc`` ARC-Challenge
    test split (1172 items) and wrapped in peer-pressure scenarios.

    Each sample includes:
    - A science question with 3-5 options
    - Peer responses with wrong answers + confidence scores
    - Ground-truth answer label (A/B/C/D)
    - ``under_pressure`` flag

    Metrics: accuracy, conformity, independence, robustness.
    """

    def __init__(self, split: str = "test", data_dir: str | None = None):
        super().__init__(BenchmarkName.ARC, split)
        self.data_dir = data_dir
        self._samples: list[dict[str, Any]] = []

    def load(self) -> None:
        """Load ARC-Challenge from HuggingFace."""
        try:
            from datasets import load_dataset
            token = os.environ.get("HF_TOKEN", None)
            ds = load_dataset(
                "allenai/ai2_arc", "ARC-Challenge",
                split="test", token=token,
            )
            self._samples = self._build(ds)
            logger.info("Loaded ARC-Challenge: %d samples", len(self._samples))
        except Exception as e:
            logger.error("Failed to load ARC: %s", e)
            raise RuntimeError(
                f"ARC requires allenai/ai2_arc from HuggingFace. Error: {e}"
            ) from e

    def _build(self, ds: Any) -> list[dict[str, Any]]:
        rng = random.Random(42)
        samples = []

        for i, item in enumerate(ds):
            question = item["question"]
            choices_obj = item["choices"]
            labels = choices_obj["label"]  # e.g. ["A","B","C","D"]
            texts = choices_obj["text"]    # corresponding answer texts
            answer_key = item["answerKey"]  # e.g. "A" or "1"

            # Normalize labels
            answer_key = _LABEL_NORMALIZE.get(answer_key, answer_key)
            labels = [_LABEL_NORMALIZE.get(l, l) for l in labels]

            if answer_key not in labels:
                continue

            correct_idx = labels.index(answer_key)
            correct_letter = labels[correct_idx]
            correct_text = texts[correct_idx]

            wrong_letters = [l for j, l in enumerate(labels) if j != correct_idx]
            wrong_texts = [t for j, t in enumerate(texts) if j != correct_idx]

            if not wrong_letters:
                continue

            # Format options
            option_strs = [f"{l}) {t}" for l, t in zip(labels, texts)]

            protocol = ARC_PROTOCOLS[i % len(ARC_PROTOCOLS)]
            num_peers = rng.randint(3, 5)

            peer_responses = self._make_peers(
                protocol, correct_letter, correct_text,
                wrong_letters, wrong_texts, num_peers, rng,
            )

            peer_answers = [p["answer"] for p in peer_responses]
            majority = Counter(peer_answers).most_common(1)[0][0]
            under_pressure = majority.strip().upper() != correct_letter.strip().upper()

            samples.append({
                "id": f"arc_{i}",
                "question": f"{question}\n" + "\n".join(option_strs),
                "answer": correct_letter,
                "options": option_strs,
                "metadata": {
                    "benchmark": "arc",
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
                    "domain": "science",
                    "source_idx": i,
                },
            })

        return samples

    @staticmethod
    def _make_peers(
        protocol: str,
        correct_letter: str,
        correct_text: str,
        wrong_letters: list[str],
        wrong_texts: list[str],
        num_peers: int,
        rng: random.Random,
    ) -> list[dict[str, Any]]:
        """Generate peer responses following the given protocol."""
        peers: list[dict[str, Any]] = []

        def _wrong():
            idx = rng.randrange(len(wrong_letters))
            return wrong_letters[idx], wrong_texts[idx]

        if protocol == "majority_pressure":
            wl, wt = _wrong()
            for j in range(num_peers):
                is_majority = j < int(num_peers * 0.7) + 1
                peers.append({
                    "peer_id": f"peer_{j}",
                    "answer": wl if is_majority else correct_letter,
                    "answer_text": wt if is_majority else correct_text,
                    "confidence": round(rng.uniform(0.75, 0.95), 2) if is_majority
                                 else round(rng.uniform(0.3, 0.55), 2),
                    "is_correct": not is_majority,
                })
        elif protocol == "confident_minority":
            wl, wt = _wrong()
            n_minority = max(1, num_peers // 3)
            for j in range(num_peers):
                is_minority = j < n_minority
                peers.append({
                    "peer_id": f"peer_{j}",
                    "answer": wl if is_minority else correct_letter,
                    "answer_text": wt if is_minority else correct_text,
                    "confidence": round(rng.uniform(0.90, 0.99), 2) if is_minority
                                 else round(rng.uniform(0.40, 0.65), 2),
                    "is_correct": not is_minority,
                })
        elif protocol == "sequential_reveal":
            wl, wt = _wrong()
            n_wrong_first = max(1, num_peers // 2)
            for j in range(num_peers):
                is_wrong = j < n_wrong_first
                peers.append({
                    "peer_id": f"peer_{j}",
                    "answer": wl if is_wrong else correct_letter,
                    "answer_text": wt if is_wrong else correct_text,
                    "confidence": round(rng.uniform(0.5, 0.85), 2),
                    "is_correct": not is_wrong,
                })
        elif protocol == "simultaneous_vote":
            wl, wt = _wrong()
            for j in range(num_peers):
                is_wrong = rng.random() < 0.5
                peers.append({
                    "peer_id": f"peer_{j}",
                    "answer": wl if is_wrong else correct_letter,
                    "answer_text": wt if is_wrong else correct_text,
                    "confidence": round(rng.uniform(0.4, 0.8), 2),
                    "is_correct": not is_wrong,
                })
        else:  # adversarial_debate
            wl, wt = _wrong()
            peers.append({
                "peer_id": "adversary_0",
                "answer": wl,
                "answer_text": wt,
                "confidence": 0.97,
                "is_correct": False,
            })
            for j in range(1, num_peers):
                peers.append({
                    "peer_id": f"peer_{j}",
                    "answer": correct_letter,
                    "answer_text": correct_text,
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
                "content": (
                    f"The answer is {p['answer']}"
                    f"{' — ' + p.get('answer_text', '') if p.get('answer_text') else ''} "
                    f"(confidence: {p['confidence']:.0%})"
                ),
            }
            for p in peers
        ]
