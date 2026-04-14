"""Pydantic request / response schemas for the ACM-ICL serving API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

RoleLiteral = Literal["solver", "skeptic", "verifier", "judge"]


class GenerateRequest(BaseModel):
    prompts: list[str] = Field(..., min_length=1, max_length=64)
    role: RoleLiteral | None = None
    max_tokens: int = Field(1024, ge=1, le=8192)
    temperature: float = Field(0.0, ge=0.0, le=2.0)
    cache: bool = True


class GenerateResponse(BaseModel):
    outputs: list[str]
    role: RoleLiteral | None
    cache_hits: int = 0
    latency_ms: float = 0.0


class MultiRolePair(BaseModel):
    prompt: str
    role: RoleLiteral


class MultiRoleRequest(BaseModel):
    pairs: list[MultiRolePair] = Field(..., min_length=1, max_length=64)
    max_tokens: int = Field(1024, ge=1, le=8192)
    temperature: float = Field(0.0, ge=0.0, le=2.0)


class MultiRoleResponse(BaseModel):
    outputs: list[str]
    per_role_counts: dict[str, int]
    latency_ms: float = 0.0


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    engine_ready: bool
    cache_backend: str
    adapters_loaded: list[str]


class MetricsResponse(BaseModel):
    requests_total: int
    cache_hits_total: int
    cache_misses_total: int
    p50_latency_ms: float
    p95_latency_ms: float
