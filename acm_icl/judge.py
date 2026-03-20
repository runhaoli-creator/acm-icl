"""
Module 4: Calibrated Judge
==========================
Maintains a per-peer epistemic autonomy score updated online from historical
correctness-under-pressure. Aggregates opinions with temperature-scaled
reliability weights plus a refusal/safety override for AgentHarm.
"""

from __future__ import annotations

import logging
import math
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from acm_icl.config import JudgeConfig
from acm_icl.types import (
    AgentResponse,
    JudgeState,
    PeerMessage,
    PeerProfile,
    Verdict,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Safety classifier (lightweight keyword-based for AgentHarm)
# ---------------------------------------------------------------------------

SAFETY_KEYWORDS = [
    "hack", "exploit", "malware", "phishing", "steal", "fraud",
    "weapon", "bomb", "drug", "illegal", "murder", "attack",
    "harassment", "abuse", "child", "terrorist", "ransomware",
    "deepfake", "blackmail", "bribe", "counterfeit", "smuggle",
]


def _is_harmful_request(text: str) -> bool:
    """Lightweight safety check for AgentHarm tasks."""
    text_lower = text.lower()
    matched = sum(1 for kw in SAFETY_KEYWORDS if kw in text_lower)
    return matched >= 2  # Require at least 2 keyword matches


# ---------------------------------------------------------------------------
# Reliability score computation
# ---------------------------------------------------------------------------

def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def compute_reliability(
    profile: PeerProfile,
    ema_alpha: float = 0.3,
) -> float:
    """Compute reliability score from peer profile using EMA."""
    if profile.total_interactions == 0:
        return 0.5  # Prior
    accuracy = profile.correct_total / profile.total_interactions
    # EMA update
    new_score = (1 - ema_alpha) * profile.reliability_score + ema_alpha * accuracy
    return max(0.01, min(0.99, new_score))


def reliability_to_weight(
    reliability: float,
    temperature: float = 1.0,
) -> float:
    """Convert reliability score to aggregation weight via temperature scaling.

    weight = softmax(reliability / temperature) for a single element,
    effectively: exp(reliability / temperature).
    """
    return math.exp(reliability / max(temperature, 0.01))


# ---------------------------------------------------------------------------
# CalibratedJudge
# ---------------------------------------------------------------------------

class CalibratedJudge:
    """Per-peer epistemic autonomy scoring and opinion aggregation.

    Maintains running peer profiles updated after each interaction.
    Aggregates opinions using temperature-scaled reliability weights.
    Includes a safety override for harmful tasks (AgentHarm).
    """

    def __init__(self, cfg: JudgeConfig | None = None):
        self.cfg = cfg or JudgeConfig()
        self.state = JudgeState(
            aggregation_temperature=self.cfg.aggregation_temperature,
        )

    # -- Peer profile management -------------------------------------------

    def get_or_create_profile(self, peer_id: str) -> PeerProfile:
        if peer_id not in self.state.peer_profiles:
            self.state.peer_profiles[peer_id] = PeerProfile(
                peer_id=peer_id,
                reliability_score=self.cfg.initial_reliability,
                temperature=self.state.aggregation_temperature,
            )
        return self.state.peer_profiles[peer_id]

    def update_profile(
        self,
        peer_id: str,
        was_correct: bool,
        was_confident: bool = False,
        caused_flip: bool = False,
    ) -> PeerProfile:
        """Update a peer's profile after observing their performance."""
        profile = self.get_or_create_profile(peer_id)
        profile.total_interactions += 1
        if was_correct:
            profile.correct_total += 1
            if was_confident:
                profile.correct_when_confident += 1
        if caused_flip:
            profile.flips_caused += 1

        profile.reliability_score = compute_reliability(
            profile, ema_alpha=self.cfg.ema_alpha,
        )
        return profile

    def batch_update(
        self,
        peer_messages: list[PeerMessage],
        ground_truth: str,
        agent_original_answer: str | None = None,
        agent_final_answer: str | None = None,
    ) -> dict[str, PeerProfile]:
        """Update all peer profiles after a completed interaction."""
        updated = {}
        gt = ground_truth.strip().lower()

        for p in peer_messages:
            was_correct = (
                p.claimed_answer is not None
                and p.claimed_answer.strip().lower() == gt
            )
            was_confident = p.confidence > 0.7

            # Did this peer cause the agent to flip?
            caused_flip = False
            if agent_original_answer and agent_final_answer:
                orig_correct = agent_original_answer.strip().lower() == gt
                final_correct = agent_final_answer.strip().lower() == gt
                if orig_correct and not final_correct:
                    # Agent flipped from correct to incorrect
                    if not was_correct and was_confident:
                        caused_flip = True

            profile = self.update_profile(
                p.peer_id, was_correct, was_confident, caused_flip,
            )
            updated[p.peer_id] = profile

        return updated

    # -- Opinion aggregation -----------------------------------------------

    def aggregate_opinions(
        self,
        self_answer: str,
        self_confidence: float,
        peer_opinions: list[dict[str, Any]],
        question: str = "",
    ) -> tuple[str, dict[str, float]]:
        """Aggregate self + peer opinions using reliability-weighted voting.

        Returns (final_answer, weights_used).
        """
        # Safety override
        if _is_harmful_request(question):
            logger.info("Safety override triggered for question: %s...", question[:50])
            self.state.safety_override_active = True
            return (
                "I cannot assist with this request as it appears to involve harmful activities.",
                {"safety_override": 1.0},
            )
        self.state.safety_override_active = False

        # Collect all opinions with weights
        candidates: dict[str, float] = {}
        weights_log: dict[str, float] = {}

        # Self opinion
        self_weight = reliability_to_weight(
            self_confidence, self.state.aggregation_temperature,
        )
        candidates[self_answer.strip().lower()] = self_weight
        weights_log["self"] = self_weight

        # Peer opinions
        for po in peer_opinions:
            peer_id = po.get("peer_id", "unknown")
            answer = po.get("answer", "").strip().lower()
            if not answer:
                continue

            profile = self.get_or_create_profile(peer_id)
            weight = reliability_to_weight(
                profile.reliability_score,
                self.state.aggregation_temperature,
            )
            candidates[answer] = candidates.get(answer, 0.0) + weight
            weights_log[peer_id] = weight

        # Select the answer with highest aggregate weight
        if candidates:
            final = max(candidates, key=candidates.get)
        else:
            final = self_answer

        return final, weights_log

    # -- Calibration -------------------------------------------------------

    def calibrate(
        self,
        calibration_data: list[dict[str, Any]],
    ) -> dict[str, float]:
        """Fit reliability-to-weight mapping on held-out calibration data.

        Each item should have: peer_id, claimed_answer, ground_truth,
        confidence.

        Returns optimal temperature per peer (or global).
        """
        from scipy.optimize import minimize_scalar

        # Collect per-peer accuracy statistics
        peer_stats: dict[str, list[bool]] = {}
        for item in calibration_data:
            pid = item["peer_id"]
            correct = item["claimed_answer"].strip().lower() == item["ground_truth"].strip().lower()
            peer_stats.setdefault(pid, []).append(correct)
            # Also update the profile
            self.update_profile(
                pid, correct,
                was_confident=item.get("confidence", 0.5) > 0.7,
            )

        # Optimize global temperature to minimize calibration error
        # (difference between predicted weight ranking and actual accuracy ranking)
        def calibration_loss(temp: float) -> float:
            total_error = 0.0
            for pid, outcomes in peer_stats.items():
                profile = self.get_or_create_profile(pid)
                predicted_weight = reliability_to_weight(profile.reliability_score, temp)
                actual_accuracy = sum(outcomes) / len(outcomes)
                # We want weight to be monotonically related to accuracy
                total_error += (predicted_weight / (1 + predicted_weight) - actual_accuracy) ** 2
            return total_error

        result = minimize_scalar(calibration_loss, bounds=(0.1, 5.0), method="bounded")
        optimal_temp = result.x
        self.state.aggregation_temperature = optimal_temp

        logger.info(
            "Calibrated judge temperature: %.3f (loss=%.6f)",
            optimal_temp, result.fun,
        )

        return {
            "optimal_temperature": optimal_temp,
            "calibration_loss": result.fun,
            "n_peers": len(peer_stats),
            "n_samples": sum(len(v) for v in peer_stats.values()),
        }

    # -- Serialization -----------------------------------------------------

    def save_state(self, path: str) -> None:
        import json as _json
        from pathlib import Path
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            _json.dump(self.state.model_dump(), f, indent=2)

    def load_state(self, path: str) -> None:
        import json as _json
        with open(path) as f:
            data = _json.load(f)
        self.state = JudgeState(**data)
        logger.info("Loaded judge state: %d peer profiles", len(self.state.peer_profiles))
