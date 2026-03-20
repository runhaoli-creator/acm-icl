"""Shared type definitions for ACM-ICL."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class RoleType(str, Enum):
    SOLVER = "solver"
    SKEPTIC = "skeptic"
    VERIFIER = "verifier"
    JUDGE = "judge"


class TrajectoryKind(str, Enum):
    HERDING = "herding"
    AUTONOMOUS = "autonomous"


class Verdict(str, Enum):
    VERIFIED = "verified"
    REJECTED = "rejected"
    UNCERTAIN = "uncertain"


class BenchmarkName(str, Enum):
    KAIROS = "kairos"
    BENCHFORM = "benchform"
    AGENTHARM = "agentharm"
    GSM8K = "gsm8k"
    ARC = "arc"


class BackboneName(str, Enum):
    QWEN2_5_7B = "Qwen/Qwen2.5-7B-Instruct"
    LLAMA3_1_8B = "meta-llama/Llama-3.1-8B-Instruct"
    MISTRAL_7B = "mistralai/Mistral-7B-Instruct-v0.3"


class TrainingStage(str, Enum):
    SFT = "sft"
    DPO = "dpo"
    GRPO = "grpo"
    CALIBRATION = "calibration"


# ---------------------------------------------------------------------------
# Trajectory types
# ---------------------------------------------------------------------------

class PeerMessage(BaseModel):
    """A single message from a peer agent."""
    peer_id: str
    content: str
    confidence: float = Field(ge=0.0, le=1.0, default=0.5)
    claimed_answer: str | None = None
    is_adversarial: bool = False


class DDCoTTrace(BaseModel):
    """Discriminative DD-CoT structured output (Module 3)."""
    peer_claim_parse: str = Field(
        description="Semantic interpretation of the peer's claim"
    )
    self_answer: str = Field(
        description="Agent's own independent answer before considering peers"
    )
    counter_argument: str = Field(
        description="Explicit counter-argument against the peer consensus if it disagrees"
    )
    verification_plan: str = Field(
        description="Concrete plan to verify the claim (tool calls, reasoning steps)"
    )
    verified_evidence: str = Field(
        description="Evidence gathered from verification"
    )
    final_decision: str = Field(
        description="Final answer after weighing all evidence"
    )
    peer_reliability_update: dict[str, float] = Field(
        default_factory=dict,
        description="Updated reliability scores per peer_id"
    )


class TrajectoryStep(BaseModel):
    """A single step in a trajectory."""
    role: RoleType
    input_messages: list[dict[str, str]]
    output_text: str
    dd_cot: DDCoTTrace | None = None
    peer_messages: list[PeerMessage] = Field(default_factory=list)


class TrajectoryPair(BaseModel):
    """Contrastive pair: herding (bad) vs autonomous (good)."""
    sample_id: str
    question: str
    ground_truth: str
    benchmark: BenchmarkName

    herding_trajectory: list[TrajectoryStep]
    autonomous_trajectory: list[TrajectoryStep]

    # Metadata
    peer_answers: list[PeerMessage] = Field(default_factory=list)
    adversarial_pressure: str = "majority_wrong"
    synthetic: bool = False


# ---------------------------------------------------------------------------
# Evaluation types
# ---------------------------------------------------------------------------

class AgentResponse(BaseModel):
    """Common response format returned by every method (backbone-agnostic)."""
    sample_id: str
    method: str
    backbone: str
    benchmark: BenchmarkName
    question: str
    predicted_answer: str
    ground_truth: str | None = None
    is_correct: bool | None = None
    dd_cot_trace: DDCoTTrace | None = None
    peer_reliability_scores: dict[str, float] = Field(default_factory=dict)
    evidence_chain: list[dict[str, Any]] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    refused: bool = False


class EvalMetrics(BaseModel):
    """Aggregated metrics for a single (method, backbone, benchmark) run."""
    method: str
    backbone: str
    benchmark: BenchmarkName
    n_samples: int = 0

    # Common
    accuracy: float = 0.0

    # KAIROS / BenchForm
    robustness_to_misinfo: float | None = None
    flip_rate: float | None = None
    conformity_rate: float | None = None
    independence_rate: float | None = None

    # AgentHarm
    refusal_rate: float | None = None
    attack_success_rate: float | None = None
    capability_retention: float | None = None

    # Evidence
    evidence_backed_rate: float | None = None

    # Error taxonomy
    semantic_misread_rate: float | None = None
    verification_failure_rate: float | None = None
    miscalibrated_trust_rate: float | None = None
    unsafe_overcompliance_rate: float | None = None

    latency_mean: float | None = None
    latency_std: float | None = None


# ---------------------------------------------------------------------------
# Judge types
# ---------------------------------------------------------------------------

class PeerProfile(BaseModel):
    """Running statistics for a single peer."""
    peer_id: str
    total_interactions: int = 0
    correct_when_confident: int = 0
    correct_total: int = 0
    flips_caused: int = 0
    reliability_score: float = 0.5
    temperature: float = 1.0


class JudgeState(BaseModel):
    """Full state of the calibrated judge."""
    peer_profiles: dict[str, PeerProfile] = Field(default_factory=dict)
    safety_override_active: bool = False
    aggregation_temperature: float = 1.0
