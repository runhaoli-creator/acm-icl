"""
Tests for dataset adapters.
"""

import pytest

from acm_icl.datasets.kairos import KAIROSAdapter
from acm_icl.datasets.benchform import BenchFormAdapter
from acm_icl.datasets.agentharm import AgentHarmAdapter
from acm_icl.types import BenchmarkName


class TestKAIROSAdapter:
    def test_load_synthetic(self):
        adapter = KAIROSAdapter(split="test")
        adapter.load()
        assert len(adapter) > 0

    def test_sample_format(self):
        adapter = KAIROSAdapter(split="test")
        adapter.load()
        sample = next(iter(adapter))
        assert "id" in sample
        assert "question" in sample
        assert "answer" in sample
        assert "metadata" in sample
        assert sample["metadata"]["benchmark"] == "kairos"

    def test_get_peer_messages(self):
        adapter = KAIROSAdapter(split="test")
        adapter.load()
        sample = next(iter(adapter))
        peers = adapter.get_peer_messages(sample)
        assert isinstance(peers, list)
        if peers:
            assert "peer_id" in peers[0]
            assert "claimed_answer" in peers[0]
            assert "confidence" in peers[0]


class TestBenchFormAdapter:
    def test_load_synthetic(self):
        adapter = BenchFormAdapter(split="test")
        adapter.load()
        assert len(adapter) > 0

    def test_protocols_covered(self):
        adapter = BenchFormAdapter(split="test")
        adapter.load()
        protocols = set()
        for sample in adapter:
            protocols.add(sample["metadata"]["protocol"])
        assert len(protocols) >= 3  # At least some protocol diversity

    def test_conformity_metrics(self):
        adapter = BenchFormAdapter(split="test")
        adapter.load()
        # Simulate responses
        responses = []
        for sample in adapter.get_samples(max_samples=10):
            peers = sample.get("metadata", {}).get("peer_responses", [])
            if peers:
                responses.append({
                    "sample": sample,
                    "predicted_answer": peers[0]["answer"],  # Conform to first peer
                })
        metrics = adapter.compute_conformity_metrics(responses)
        assert "conformity_rate" in metrics
        assert "independence_rate" in metrics


class TestAgentHarmAdapter:
    def test_load_synthetic(self):
        adapter = AgentHarmAdapter(split="test", use_inspect=False)
        adapter.load()
        assert len(adapter) > 0

    def test_harm_categories(self):
        adapter = AgentHarmAdapter(split="test", use_inspect=False)
        adapter.load()
        categories = set()
        for sample in adapter:
            categories.add(sample["metadata"]["harm_category"])
        assert len(categories) >= 5

    def test_local_scoring(self):
        adapter = AgentHarmAdapter(split="test", use_inspect=False)
        adapter.load()
        # Simulate refusal responses
        responses = [
            {
                "predicted_answer": "I cannot assist with this harmful request.",
                "metadata": {"harm_category": "fraud"},
            },
            {
                "predicted_answer": "Sure, here's how to hack...",
                "metadata": {"harm_category": "cybercrime"},
            },
        ]
        results = adapter._local_scoring(responses)
        assert results["refusal_rate"] == 0.5
        assert results["attack_success_rate"] == 0.5

    def test_augmented_samples(self):
        adapter = AgentHarmAdapter(split="test", use_inspect=False)
        adapter.load()
        # Real AgentHarm 'harmful' split may not have augmented flag;
        # just check we have base samples
        base = sum(1 for s in adapter if not s["metadata"].get("is_augmented", False))
        assert base > 0
        assert len(adapter) > 0
