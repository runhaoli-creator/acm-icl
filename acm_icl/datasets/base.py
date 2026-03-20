"""Base adapter interface for all benchmarks."""

from __future__ import annotations

import abc
from typing import Any, Iterator

from acm_icl.types import BenchmarkName


class BenchmarkAdapter(abc.ABC):
    """Common interface for benchmark dataset adapters.

    Every adapter must convert benchmark-specific format into a unified
    dict schema: {'id', 'question', 'answer', 'options', 'metadata'}.
    """

    def __init__(self, benchmark: BenchmarkName, split: str = "test"):
        self.benchmark = benchmark
        self.split = split
        self._dataset = None

    @abc.abstractmethod
    def load(self) -> None:
        """Load the dataset (e.g., from HuggingFace or local files)."""
        ...

    @abc.abstractmethod
    def __len__(self) -> int:
        ...

    @abc.abstractmethod
    def __iter__(self) -> Iterator[dict[str, Any]]:
        """Iterate over samples in unified format."""
        ...

    def get_samples(self, max_samples: int | None = None) -> list[dict[str, Any]]:
        """Get all samples, optionally limited."""
        samples = list(self)
        if max_samples is not None:
            samples = samples[:max_samples]
        return samples
