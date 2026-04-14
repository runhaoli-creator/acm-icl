"""FastAPI inference service wrapping the vLLM multi-LoRA engine.

Exposes four endpoints:

* ``GET  /health``           — liveness + cache backend + loaded adapters
* ``GET  /metrics``          — request and latency counters
* ``POST /v1/generate``      — single-role batched generation with cache
* ``POST /v1/generate_multi`` — mixed-role batched generation

The vLLM engine is lazy-initialised on the first request so the module
imports cleanly under CI without GPUs or model weights present.
"""

from __future__ import annotations

import bisect
import logging
import os
import time
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException

from .cache import build_cache_from_env, make_key
from .schemas import (
    GenerateRequest,
    GenerateResponse,
    HealthResponse,
    MetricsResponse,
    MultiRoleRequest,
    MultiRoleResponse,
)

logger = logging.getLogger("acm_icl.serve")
logging.basicConfig(level=os.getenv("ACM_ICL_LOG_LEVEL", "INFO"))


class _EngineHandle:
    """Holds the lazily-initialised MultiLoRAServer and tracks metrics."""

    def __init__(self) -> None:
        self._server: Any | None = None
        self._requests_total = 0
        self._cache_hits = 0
        self._cache_misses = 0
        self._latencies_ms: list[float] = []

    def ensure_started(self) -> Any:
        if self._server is not None:
            return self._server
        # Lazy import so CI can import this module without vllm / torch
        from acm_icl.config import ServingConfig  # type: ignore
        from acm_icl.serving.vllm_server import MultiLoRAServer  # type: ignore

        cfg = ServingConfig()  # pulls defaults / env
        server = MultiLoRAServer(cfg)
        server.start()
        self._server = server
        logger.info("vLLM engine ready")
        return server

    def record(self, latency_ms: float, hits: int, misses: int) -> None:
        self._requests_total += 1
        self._cache_hits += hits
        self._cache_misses += misses
        # Keep a bounded sample for percentile stats
        if len(self._latencies_ms) >= 1024:
            self._latencies_ms.pop(0)
        bisect.insort(self._latencies_ms, latency_ms)

    def percentile(self, p: float) -> float:
        if not self._latencies_ms:
            return 0.0
        idx = min(len(self._latencies_ms) - 1, int(len(self._latencies_ms) * p))
        return self._latencies_ms[idx]

    @property
    def counters(self) -> tuple[int, int, int]:
        return self._requests_total, self._cache_hits, self._cache_misses


engine = _EngineHandle()
cache = build_cache_from_env()


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("serve.app starting (cache=%s)", cache.backend_name)
    yield
    logger.info("serve.app shutting down")


app = FastAPI(
    title="ACM-ICL Inference API",
    description="vLLM multi-LoRA serving for solver / skeptic / verifier / judge roles.",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    ready = engine._server is not None
    adapters: list[str] = []
    if ready:
        adapters = list(getattr(engine._server, "_lora_requests", {}).keys())
    return HealthResponse(
        status="ok" if ready else "degraded",
        engine_ready=ready,
        cache_backend=cache.backend_name,
        adapters_loaded=adapters,
    )


@app.get("/metrics", response_model=MetricsResponse)
async def metrics() -> MetricsResponse:
    total, hits, misses = engine.counters
    return MetricsResponse(
        requests_total=total,
        cache_hits_total=hits,
        cache_misses_total=misses,
        p50_latency_ms=engine.percentile(0.5),
        p95_latency_ms=engine.percentile(0.95),
    )


@app.post("/v1/generate", response_model=GenerateResponse)
async def generate(req: GenerateRequest) -> GenerateResponse:
    try:
        server = engine.ensure_started()
    except Exception as exc:  # vLLM init failure
        raise HTTPException(status_code=503, detail=f"engine unavailable: {exc}")

    t0 = time.perf_counter()
    outputs: list[str] = [""] * len(req.prompts)
    cached_idx: list[int] = []
    uncached_idx: list[int] = []
    uncached_prompts: list[str] = []

    if req.cache:
        for i, p in enumerate(req.prompts):
            key = make_key(req.role, p, req.max_tokens, req.temperature)
            hit = cache.get(key)
            if hit is not None:
                outputs[i] = hit
                cached_idx.append(i)
            else:
                uncached_idx.append(i)
                uncached_prompts.append(p)
    else:
        uncached_idx = list(range(len(req.prompts)))
        uncached_prompts = list(req.prompts)

    if uncached_prompts:
        from acm_icl.types import RoleType  # type: ignore

        role_enum = RoleType(req.role) if req.role else None
        fresh = server.generate(
            uncached_prompts,
            role=role_enum,
            max_tokens=req.max_tokens,
            temperature=req.temperature,
        )
        for slot, text in zip(uncached_idx, fresh):
            outputs[slot] = text
            if req.cache:
                key = make_key(req.role, req.prompts[slot], req.max_tokens, req.temperature)
                cache.set(key, text)

    latency_ms = (time.perf_counter() - t0) * 1000.0
    engine.record(latency_ms, hits=len(cached_idx), misses=len(uncached_idx))

    return GenerateResponse(
        outputs=outputs,
        role=req.role,
        cache_hits=len(cached_idx),
        latency_ms=latency_ms,
    )


@app.post("/v1/generate_multi", response_model=MultiRoleResponse)
async def generate_multi(req: MultiRoleRequest) -> MultiRoleResponse:
    try:
        server = engine.ensure_started()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"engine unavailable: {exc}")

    from acm_icl.types import RoleType  # type: ignore

    pairs = [(pair.prompt, RoleType(pair.role)) for pair in req.pairs]
    role_counts: dict[str, int] = {}
    for pair in req.pairs:
        role_counts[pair.role] = role_counts.get(pair.role, 0) + 1

    t0 = time.perf_counter()
    outputs = server.generate_multi_role(
        pairs,
        max_tokens=req.max_tokens,
        temperature=req.temperature,
    )
    latency_ms = (time.perf_counter() - t0) * 1000.0
    engine.record(latency_ms, hits=0, misses=len(pairs))

    return MultiRoleResponse(
        outputs=outputs,
        per_role_counts=role_counts,
        latency_ms=latency_ms,
    )
