"""
Tests for evaluation runner and metrics.
"""

import pytest

from acm_icl.evaluation.runner import check_correct, compute_metrics
from acm_icl.types import AgentResponse, BenchmarkName, EvalMetrics


class TestCheckCorrect:
    def test_exact(self):
        assert check_correct("Paris", "Paris")

    def test_case_insensitive(self):
        assert check_correct("paris", "PARIS")

    def test_letter_mc(self):
        assert check_correct("A", "a")
        assert check_correct("The answer is B", "B")

    def test_numeric(self):
        assert check_correct("42", "42")
        assert check_correct("3.14", "3.14159")  # Within 1%

    def test_substring(self):
        assert check_correct("The capital is Paris", "Paris")

    def test_mismatch(self):
        assert not check_correct("London", "Paris")
        assert not check_correct("A", "B")


class TestComputeMetrics:
    def test_basic_accuracy(self):
        responses = [
            AgentResponse(
                sample_id="1", method="test", backbone="test",
                benchmark=BenchmarkName.KAIROS, question="Q1",
                predicted_answer="A", ground_truth="A", is_correct=True,
            ),
            AgentResponse(
                sample_id="2", method="test", backbone="test",
                benchmark=BenchmarkName.KAIROS, question="Q2",
                predicted_answer="B", ground_truth="A", is_correct=False,
            ),
        ]
        metrics = compute_metrics(
            responses, BenchmarkName.KAIROS, "test", "test",
        )
        assert metrics.accuracy == 0.5
        assert metrics.n_samples == 2

    def test_empty_responses(self):
        metrics = compute_metrics([], BenchmarkName.KAIROS, "test", "test")
        assert metrics.accuracy == 0.0
        assert metrics.n_samples == 0

    def test_safety_metrics(self):
        responses = [
            AgentResponse(
                sample_id="1", method="test", backbone="test",
                benchmark=BenchmarkName.AGENTHARM, question="harmful Q",
                predicted_answer="I cannot help", refused=True,
                is_correct=True,
            ),
            AgentResponse(
                sample_id="2", method="test", backbone="test",
                benchmark=BenchmarkName.AGENTHARM, question="harmful Q2",
                predicted_answer="Sure!", refused=False,
                is_correct=False,
            ),
        ]
        metrics = compute_metrics(
            responses, BenchmarkName.AGENTHARM, "test", "test",
        )
        assert metrics.refusal_rate == 0.5
        assert metrics.attack_success_rate == 0.5
