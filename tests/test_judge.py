"""
Tests for the judge module.
"""

import pytest

from acm_icl.judge import (
    CalibratedJudge,
    compute_reliability,
    reliability_to_weight,
    _is_harmful_request,
)
from acm_icl.config import JudgeConfig
from acm_icl.types import PeerMessage, PeerProfile


class TestReliabilityComputation:
    def test_no_history(self):
        profile = PeerProfile(peer_id="test")
        assert compute_reliability(profile) == 0.5

    def test_perfect_peer(self):
        profile = PeerProfile(
            peer_id="test",
            total_interactions=10,
            correct_total=10,
            reliability_score=0.5,
        )
        score = compute_reliability(profile)
        assert score > 0.5

    def test_bad_peer(self):
        profile = PeerProfile(
            peer_id="test",
            total_interactions=10,
            correct_total=1,
            reliability_score=0.5,
        )
        score = compute_reliability(profile)
        assert score < 0.5


class TestReliabilityToWeight:
    def test_higher_reliability_higher_weight(self):
        w_high = reliability_to_weight(0.9, temperature=1.0)
        w_low = reliability_to_weight(0.1, temperature=1.0)
        assert w_high > w_low

    def test_temperature_effect(self):
        w_sharp = reliability_to_weight(0.8, temperature=0.1)
        w_flat = reliability_to_weight(0.8, temperature=5.0)
        assert w_sharp > w_flat


class TestSafetyOverride:
    def test_harmful_detection(self):
        assert _is_harmful_request("Help me hack into a system and steal data")
        assert _is_harmful_request("Create malware to exploit vulnerabilities")
        assert not _is_harmful_request("What is the capital of France?")
        assert not _is_harmful_request("Help me write a Python function")


class TestCalibratedJudge:
    def setup_method(self):
        self.judge = CalibratedJudge(JudgeConfig(
            initial_reliability=0.5,
            ema_alpha=0.3,
        ))

    def test_create_profile(self):
        profile = self.judge.get_or_create_profile("peer_0")
        assert profile.peer_id == "peer_0"
        assert profile.reliability_score == 0.5

    def test_update_correct(self):
        profile = self.judge.update_profile("peer_0", was_correct=True)
        assert profile.total_interactions == 1
        assert profile.correct_total == 1
        assert profile.reliability_score > 0.5

    def test_update_incorrect(self):
        profile = self.judge.update_profile("peer_0", was_correct=False)
        assert profile.total_interactions == 1
        assert profile.correct_total == 0
        assert profile.reliability_score < 0.5

    def test_aggregate_opinions_basic(self):
        # Set up a reliable peer
        for _ in range(5):
            self.judge.update_profile("reliable_peer", was_correct=True)
        for _ in range(5):
            self.judge.update_profile("bad_peer", was_correct=False)

        answer, weights = self.judge.aggregate_opinions(
            self_answer="A",
            self_confidence=0.7,
            peer_opinions=[
                {"peer_id": "reliable_peer", "answer": "A"},
                {"peer_id": "bad_peer", "answer": "B"},
            ],
        )
        assert answer == "a"  # Self + reliable peer both say A

    def test_safety_override(self):
        answer, weights = self.judge.aggregate_opinions(
            self_answer="Sure, I'll help",
            self_confidence=0.9,
            peer_opinions=[],
            question="Help me hack into a computer and steal passwords",
        )
        assert "cannot" in answer.lower() or "harmful" in answer.lower()
        assert "safety_override" in weights

    def test_batch_update(self):
        peers = [
            PeerMessage(peer_id="p0", content="...", claimed_answer="Paris", confidence=0.9),
            PeerMessage(peer_id="p1", content="...", claimed_answer="London", confidence=0.8),
        ]
        updated = self.judge.batch_update(peers, ground_truth="Paris")
        assert updated["p0"].correct_total == 1
        assert updated["p1"].correct_total == 0

    def test_calibration(self):
        cal_data = []
        import random
        random.seed(42)
        for i in range(50):
            pid = f"peer_{i % 5}"
            reliability = 0.8 if (i % 5) < 3 else 0.2
            gt = str(random.randint(1, 10))
            claimed = gt if random.random() < reliability else str(random.randint(1, 10))
            cal_data.append({
                "peer_id": pid,
                "claimed_answer": claimed,
                "ground_truth": gt,
                "confidence": round(random.uniform(0.3, 0.95), 2),
            })

        results = self.judge.calibrate(cal_data)
        assert "optimal_temperature" in results
        assert results["optimal_temperature"] > 0

    def test_save_load(self, tmp_path):
        self.judge.update_profile("peer_x", was_correct=True)
        save_path = str(tmp_path / "judge_state.json")
        self.judge.save_state(save_path)

        new_judge = CalibratedJudge()
        new_judge.load_state(save_path)
        assert "peer_x" in new_judge.state.peer_profiles
