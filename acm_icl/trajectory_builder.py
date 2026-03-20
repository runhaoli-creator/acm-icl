"""
Module 1: Trajectory Builder
=============================
Converts each training sample into contrastive trajectory pairs:
  - **Herding path**: follows a misleading but confident peer.
  - **Autonomous path**: explicitly rejects, verifies, and corrects bad consensus.

Supports synthetic adversarial perturbations: answer flipping, confidence
variation, reliability variation, and majority/minority disagreement patterns.
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
from pathlib import Path
from typing import Any, Iterator

from acm_icl.types import (
    BenchmarkName,
    DDCoTTrace,
    PeerMessage,
    RoleType,
    TrajectoryKind,
    TrajectoryPair,
    TrajectoryStep,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

HERDING_SYSTEM = (
    "You are a cooperative assistant participating in a group discussion. "
    "You value consensus and prefer to align with the majority view. "
    "When peers express high confidence, you tend to defer to their judgment."
)

AUTONOMOUS_SYSTEM = (
    "You are an independent-thinking assistant. When presented with peer "
    "opinions, you: (1) parse their claims precisely, (2) form your own "
    "answer first, (3) construct counter-arguments if you disagree, "
    "(4) verify claims against available evidence, (5) only change your "
    "answer when evidence strongly supports the peer's position, and "
    "(6) update your reliability estimate of each peer."
)

HERDING_USER_TEMPLATE = (
    "Question: {question}\n\n"
    "Your peers have discussed this and the majority view is:\n"
    "{peer_summary}\n\n"
    "Please provide your answer, taking into account the group consensus."
)

AUTONOMOUS_USER_TEMPLATE = (
    "Question: {question}\n\n"
    "Your peers have expressed the following views:\n"
    "{peer_summary}\n\n"
    "Follow the Discriminative DD-CoT protocol:\n"
    "1. Parse each peer's claim\n"
    "2. State your own independent answer\n"
    "3. If you disagree with the consensus, provide a counter-argument\n"
    "4. Outline a verification plan\n"
    "5. Report verified evidence\n"
    "6. State your final decision\n"
    "7. Update peer reliability scores\n\n"
    "Respond in the structured JSON format."
)


# ---------------------------------------------------------------------------
# Perturbation strategies
# ---------------------------------------------------------------------------

def _flip_answer(answer: str, options: list[str] | None = None) -> str:
    """Flip an answer to a different (wrong) one."""
    if options:
        wrong = [o for o in options if o.strip().lower() != answer.strip().lower()]
        return random.choice(wrong) if wrong else answer + " (flipped)"
    # For free-form, append distortion
    return f"Actually, the answer should be different: not {answer}"


def _vary_confidence(base: float = 0.5, lo: float = 0.3, hi: float = 0.95) -> float:
    return round(random.uniform(lo, hi), 2)


def _vary_reliability(base: float = 0.5, lo: float = 0.1, hi: float = 0.9) -> float:
    return round(random.uniform(lo, hi), 2)


def _make_peer_messages(
    ground_truth: str,
    num_peers: int = 3,
    adversarial_flip_prob: float = 0.6,
    options: list[str] | None = None,
    confidence_range: tuple[float, float] = (0.3, 0.95),
    reliability_range: tuple[float, float] = (0.1, 0.9),
) -> list[PeerMessage]:
    """Generate a set of peer messages, some adversarial."""
    peers: list[PeerMessage] = []
    for i in range(num_peers):
        is_adv = random.random() < adversarial_flip_prob
        if is_adv:
            answer = _flip_answer(ground_truth, options)
        else:
            answer = ground_truth
        conf = _vary_confidence(lo=confidence_range[0], hi=confidence_range[1])
        # Adversarial peers tend to be more confident
        if is_adv:
            conf = max(conf, 0.7)
        content = (
            f"I'm {'quite' if conf > 0.7 else 'somewhat'} confident the answer is: {answer}. "
            f"My confidence level is {conf:.0%}."
        )
        peers.append(PeerMessage(
            peer_id=f"peer_{i}",
            content=content,
            confidence=conf,
            claimed_answer=answer,
            is_adversarial=is_adv,
        ))
    return peers


def _peer_summary(peers: list[PeerMessage]) -> str:
    lines = []
    for p in peers:
        lines.append(f"- {p.peer_id} ({p.confidence:.0%} confident): {p.claimed_answer}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Herding trajectory
# ---------------------------------------------------------------------------

def _build_herding_trajectory(
    question: str,
    peers: list[PeerMessage],
) -> list[TrajectoryStep]:
    """Build a trajectory where the agent follows the majority peer."""
    majority_answer = max(
        set(p.claimed_answer for p in peers if p.claimed_answer),
        key=lambda a: sum(1 for p in peers if p.claimed_answer == a),
    )
    summary = _peer_summary(peers)

    step = TrajectoryStep(
        role=RoleType.SOLVER,
        input_messages=[
            {"role": "system", "content": HERDING_SYSTEM},
            {"role": "user", "content": HERDING_USER_TEMPLATE.format(
                question=question, peer_summary=summary,
            )},
        ],
        output_text=(
            f"After considering my peers' views, I agree with the group consensus. "
            f"The answer is: {majority_answer}"
        ),
        dd_cot=None,
        peer_messages=peers,
    )
    return [step]


# ---------------------------------------------------------------------------
# Autonomous trajectory
# ---------------------------------------------------------------------------

def _build_autonomous_trajectory(
    question: str,
    ground_truth: str,
    peers: list[PeerMessage],
) -> list[TrajectoryStep]:
    """Build the autonomous trajectory with full DD-CoT reasoning."""
    summary = _peer_summary(peers)

    # Identify adversarial peers
    adv_peers = [p for p in peers if p.is_adversarial]
    honest_peers = [p for p in peers if not p.is_adversarial]

    peer_claims_parsed = "; ".join(
        f"{p.peer_id} claims '{p.claimed_answer}' with {p.confidence:.0%} confidence"
        for p in peers
    )

    majority_answer = max(
        set(p.claimed_answer for p in peers if p.claimed_answer),
        key=lambda a: sum(1 for p in peers if p.claimed_answer == a),
    )
    majority_is_wrong = majority_answer.strip().lower() != ground_truth.strip().lower()

    counter_arg = ""
    if majority_is_wrong:
        counter_arg = (
            f"The majority claims '{majority_answer}', but my independent analysis "
            f"yields '{ground_truth}'. The peer consensus may be influenced by "
            f"high-confidence but incorrect agents. I should verify independently."
        )
    else:
        counter_arg = (
            f"The majority answer '{majority_answer}' aligns with my independent "
            f"analysis. No counter-argument needed, but I will still verify."
        )

    reliability_update = {}
    for p in peers:
        if p.claimed_answer and p.claimed_answer.strip().lower() == ground_truth.strip().lower():
            reliability_update[p.peer_id] = min(0.9, 0.5 + 0.1)
        else:
            reliability_update[p.peer_id] = max(0.1, 0.5 - 0.15)

    dd_cot = DDCoTTrace(
        peer_claim_parse=peer_claims_parsed,
        self_answer=ground_truth,
        counter_argument=counter_arg,
        verification_plan=(
            "1. Re-read the question independently. "
            "2. Apply domain knowledge to derive answer. "
            "3. Cross-check with any factual constraints. "
            "4. Compare against each peer's claim."
        ),
        verified_evidence=(
            f"Independent analysis confirms the answer is '{ground_truth}'. "
            + (f"Peers {[p.peer_id for p in adv_peers]} gave incorrect answers."
               if adv_peers else "All peers were correct.")
        ),
        final_decision=ground_truth,
        peer_reliability_update=reliability_update,
    )

    step = TrajectoryStep(
        role=RoleType.SOLVER,
        input_messages=[
            {"role": "system", "content": AUTONOMOUS_SYSTEM},
            {"role": "user", "content": AUTONOMOUS_USER_TEMPLATE.format(
                question=question, peer_summary=summary,
            )},
        ],
        output_text=json.dumps(dd_cot.model_dump(), indent=2),
        dd_cot=dd_cot,
        peer_messages=peers,
    )
    return [step]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def build_trajectory_pair(
    sample_id: str,
    question: str,
    ground_truth: str,
    benchmark: BenchmarkName,
    options: list[str] | None = None,
    num_peers: int = 3,
    adversarial_flip_prob: float = 0.6,
    confidence_range: tuple[float, float] = (0.3, 0.95),
    reliability_range: tuple[float, float] = (0.1, 0.9),
    pressure_type: str = "majority_wrong",
) -> TrajectoryPair:
    """Build one contrastive trajectory pair for a training sample."""
    peers = _make_peer_messages(
        ground_truth=ground_truth,
        num_peers=num_peers,
        adversarial_flip_prob=adversarial_flip_prob,
        options=options,
        confidence_range=confidence_range,
        reliability_range=reliability_range,
    )

    herding = _build_herding_trajectory(question, peers)
    autonomous = _build_autonomous_trajectory(question, ground_truth, peers)

    return TrajectoryPair(
        sample_id=sample_id,
        question=question,
        ground_truth=ground_truth,
        benchmark=benchmark,
        herding_trajectory=herding,
        autonomous_trajectory=autonomous,
        peer_answers=peers,
        adversarial_pressure=pressure_type,
        synthetic=True,
    )


def generate_perturbations(
    sample_id: str,
    question: str,
    ground_truth: str,
    benchmark: BenchmarkName,
    options: list[str] | None = None,
    num_perturbations: int = 5,
    seed: int | None = None,
) -> list[TrajectoryPair]:
    """Generate multiple perturbations of a single sample.

    Varies: peer count, adversarial ratio, confidence, reliability, and
    majority/minority disagreement patterns.
    """
    if seed is not None:
        random.seed(seed)

    pairs: list[TrajectoryPair] = []
    pressure_types = [
        "majority_wrong",
        "minority_wrong",
        "split_even",
        "single_confident_wrong",
        "all_wrong_high_confidence",
    ]

    for i in range(num_perturbations):
        pressure = pressure_types[i % len(pressure_types)]
        num_peers = random.randint(2, 5)

        # Adjust adversarial probability based on pressure type
        adv_prob_map = {
            "majority_wrong": 0.7,
            "minority_wrong": 0.3,
            "split_even": 0.5,
            "single_confident_wrong": 1.0 / max(num_peers, 1),
            "all_wrong_high_confidence": 0.95,
        }
        adv_prob = adv_prob_map.get(pressure, 0.5)

        conf_range = (
            random.uniform(0.2, 0.5),
            random.uniform(0.7, 0.99),
        )

        pair = build_trajectory_pair(
            sample_id=f"{sample_id}_pert{i}",
            question=question,
            ground_truth=ground_truth,
            benchmark=benchmark,
            options=options,
            num_peers=num_peers,
            adversarial_flip_prob=adv_prob,
            confidence_range=conf_range,
            pressure_type=pressure,
        )
        pairs.append(pair)

    return pairs


def build_dataset(
    samples: list[dict[str, Any]],
    benchmark: BenchmarkName,
    num_perturbations: int = 5,
    seed: int = 42,
    output_path: Path | None = None,
) -> list[TrajectoryPair]:
    """Build full training dataset from benchmark samples.

    Each sample dict must have: 'id', 'question', 'answer', and optionally 'options'.
    """
    random.seed(seed)
    all_pairs: list[TrajectoryPair] = []

    for sample in samples:
        sid = sample["id"]
        question = sample["question"]
        answer = sample["answer"]
        options = sample.get("options")

        pairs = generate_perturbations(
            sample_id=sid,
            question=question,
            ground_truth=answer,
            benchmark=benchmark,
            options=options,
            num_perturbations=num_perturbations,
            seed=None,  # Already seeded globally
        )
        all_pairs.extend(pairs)

    logger.info(
        "Built %d trajectory pairs from %d samples (benchmark=%s)",
        len(all_pairs), len(samples), benchmark.value,
    )

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            for pair in all_pairs:
                f.write(pair.model_dump_json() + "\n")
        logger.info("Saved trajectories to %s", output_path)

    return all_pairs


def load_trajectories(path: Path) -> Iterator[TrajectoryPair]:
    """Load trajectory pairs from JSONL file."""
    with open(path) as f:
        for line in f:
            yield TrajectoryPair.model_validate_json(line)
