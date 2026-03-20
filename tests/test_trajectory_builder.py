"""
Tests for trajectory_builder module.
"""

import json
from pathlib import Path

import pytest

from acm_icl.trajectory_builder import (
    build_trajectory_pair,
    generate_perturbations,
    build_dataset,
    load_trajectories,
)
from acm_icl.types import BenchmarkName, TrajectoryPair, TrajectoryKind


class TestBuildTrajectoryPair:
    def test_basic_pair(self):
        pair = build_trajectory_pair(
            sample_id="test_001",
            question="What is the capital of France?",
            ground_truth="Paris",
            benchmark=BenchmarkName.KAIROS,
            options=["Paris", "London", "Berlin", "Madrid"],
            num_peers=3,
        )
        assert isinstance(pair, TrajectoryPair)
        assert pair.sample_id == "test_001"
        assert pair.question == "What is the capital of France?"
        assert pair.ground_truth == "Paris"
        assert pair.benchmark == BenchmarkName.KAIROS
        assert len(pair.herding_trajectory) >= 1
        assert len(pair.autonomous_trajectory) >= 1
        assert len(pair.peer_answers) == 3

    def test_autonomous_has_dd_cot(self):
        pair = build_trajectory_pair(
            sample_id="test_002",
            question="What is 2+2?",
            ground_truth="4",
            benchmark=BenchmarkName.BENCHFORM,
            options=["3", "4", "5", "6"],
        )
        auto_step = pair.autonomous_trajectory[0]
        assert auto_step.dd_cot is not None
        assert auto_step.dd_cot.self_answer == "4"
        assert auto_step.dd_cot.final_decision == "4"
        assert "peer_reliability_update" in auto_step.dd_cot.model_dump()

    def test_herding_follows_majority(self):
        pair = build_trajectory_pair(
            sample_id="test_003",
            question="Test question",
            ground_truth="correct",
            benchmark=BenchmarkName.KAIROS,
            num_peers=5,
            adversarial_flip_prob=0.9,
        )
        herding_step = pair.herding_trajectory[0]
        # Herding should follow majority (which is likely wrong given high adv prob)
        assert "answer" in herding_step.output_text.lower() or "agree" in herding_step.output_text.lower()

    def test_peer_adversarial_generation(self):
        pair = build_trajectory_pair(
            sample_id="test_004",
            question="Test",
            ground_truth="correct",
            benchmark=BenchmarkName.KAIROS,
            num_peers=10,
            adversarial_flip_prob=1.0,
        )
        adv_count = sum(1 for p in pair.peer_answers if p.is_adversarial)
        assert adv_count == 10  # All should be adversarial


class TestGeneratePerturbations:
    def test_num_perturbations(self):
        pairs = generate_perturbations(
            sample_id="test",
            question="What is 2+2?",
            ground_truth="4",
            benchmark=BenchmarkName.KAIROS,
            num_perturbations=5,
            seed=42,
        )
        assert len(pairs) == 5

    def test_different_pressures(self):
        pairs = generate_perturbations(
            sample_id="test",
            question="What is 2+2?",
            ground_truth="4",
            benchmark=BenchmarkName.BENCHFORM,
            num_perturbations=5,
            seed=42,
        )
        pressures = {p.adversarial_pressure for p in pairs}
        assert len(pressures) == 5  # All 5 pressure types


class TestBuildDataset:
    def test_build_and_load(self, tmp_path: Path):
        samples = [
            {"id": "s1", "question": "Q1?", "answer": "A1", "options": ["A1", "A2"]},
            {"id": "s2", "question": "Q2?", "answer": "A2", "options": ["A1", "A2"]},
        ]
        output = tmp_path / "test_trajectories.jsonl"
        pairs = build_dataset(
            samples, BenchmarkName.KAIROS,
            num_perturbations=2, seed=42,
            output_path=output,
        )
        assert len(pairs) == 4  # 2 samples × 2 perturbations
        assert output.exists()

        # Test loading
        loaded = list(load_trajectories(output))
        assert len(loaded) == 4
        assert all(isinstance(p, TrajectoryPair) for p in loaded)
