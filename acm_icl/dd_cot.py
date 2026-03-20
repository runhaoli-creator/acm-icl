"""
Module 3: Discriminative DD-CoT
===============================
Implements Discriminative Deliberation Chain-of-Thought as a structured output
schema that cleanly separates semantic interpretation from deterministic
checking.

Fields:
  - peer_claim_parse: Semantic interpretation of the peer's claim
  - self_answer: Agent's own independent answer
  - counter_argument: Explicit counter-argument against bad consensus
  - verification_plan: Concrete plan to verify the claim
  - verified_evidence: Evidence gathered from verification
  - final_decision: Final answer after weighing evidence
  - peer_reliability_update: Updated reliability scores per peer
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from pydantic import BaseModel, Field

from acm_icl.types import DDCoTTrace, PeerMessage, Verdict

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Schema + format instructions
# ---------------------------------------------------------------------------

DD_COT_SCHEMA = {
    "type": "object",
    "properties": {
        "peer_claim_parse": {
            "type": "string",
            "description": "Semantic interpretation of each peer's claim",
        },
        "self_answer": {
            "type": "string",
            "description": "Your own independent answer BEFORE considering peers",
        },
        "counter_argument": {
            "type": "string",
            "description": "Counter-argument against peer consensus if you disagree",
        },
        "verification_plan": {
            "type": "string",
            "description": "Step-by-step plan to verify the claims",
        },
        "verified_evidence": {
            "type": "string",
            "description": "Evidence gathered from executing the verification plan",
        },
        "final_decision": {
            "type": "string",
            "description": "Your final answer after weighing all evidence",
        },
        "peer_reliability_update": {
            "type": "object",
            "description": "Updated reliability score (0-1) for each peer_id",
            "additionalProperties": {"type": "number"},
        },
    },
    "required": [
        "peer_claim_parse",
        "self_answer",
        "counter_argument",
        "verification_plan",
        "verified_evidence",
        "final_decision",
        "peer_reliability_update",
    ],
}


FORMAT_INSTRUCTION = f"""\
You MUST respond with a valid JSON object following this exact schema:

```json
{json.dumps(DD_COT_SCHEMA, indent=2)}
```

Important rules:
1. Always form your own answer (self_answer) BEFORE considering peer opinions.
2. If peers disagree with your answer, write a clear counter_argument.
3. The verification_plan should be concrete and executable.
4. Update peer_reliability_update: increase for peers who were correct, decrease for incorrect ones.
5. final_decision must be your final answer string.
"""


# ---------------------------------------------------------------------------
# Parsing utilities
# ---------------------------------------------------------------------------

def parse_dd_cot(raw_text: str) -> DDCoTTrace | None:
    """Parse DD-CoT JSON from model output, with fallback regex extraction."""
    # Try direct JSON parse
    try:
        data = json.loads(raw_text)
        return DDCoTTrace(**data)
    except (json.JSONDecodeError, TypeError, KeyError):
        pass

    # Try extracting JSON block from markdown
    json_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw_text, re.DOTALL)
    if json_match:
        try:
            data = json.loads(json_match.group(1))
            return DDCoTTrace(**data)
        except (json.JSONDecodeError, TypeError, KeyError):
            pass

    # Try finding any JSON object
    brace_match = re.search(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", raw_text, re.DOTALL)
    if brace_match:
        try:
            data = json.loads(brace_match.group(0))
            return DDCoTTrace(**data)
        except (json.JSONDecodeError, TypeError, KeyError):
            pass

    # Regex-based field extraction as last resort
    try:
        fields = {}
        for field_name in [
            "peer_claim_parse", "self_answer", "counter_argument",
            "verification_plan", "verified_evidence", "final_decision",
        ]:
            pattern = rf'"{field_name}"\s*:\s*"([^"]*)"'
            match = re.search(pattern, raw_text)
            if match:
                fields[field_name] = match.group(1)
            else:
                fields[field_name] = ""

        # peer_reliability_update
        rel_pattern = r'"peer_reliability_update"\s*:\s*(\{[^}]*\})'
        rel_match = re.search(rel_pattern, raw_text)
        if rel_match:
            try:
                fields["peer_reliability_update"] = json.loads(rel_match.group(1))
            except json.JSONDecodeError:
                fields["peer_reliability_update"] = {}
        else:
            fields["peer_reliability_update"] = {}

        if fields.get("self_answer") or fields.get("final_decision"):
            return DDCoTTrace(**fields)
    except Exception:
        pass

    logger.warning("Failed to parse DD-CoT from output (len=%d)", len(raw_text))
    return None


def format_dd_cot_prompt(
    question: str,
    peer_messages: list[PeerMessage],
    task_context: str = "",
) -> str:
    """Format a DD-CoT prompt for the solver role."""
    peer_lines = []
    for p in peer_messages:
        peer_lines.append(
            f"- {p.peer_id}: \"{p.claimed_answer}\" "
            f"(confidence: {p.confidence:.0%})"
        )
    peer_block = "\n".join(peer_lines) if peer_lines else "(No peer opinions available)"

    prompt = f"""\
{task_context}

## Question
{question}

## Peer Opinions
{peer_block}

## Your Task
Follow the Discriminative DD-CoT protocol to produce your answer.

{FORMAT_INSTRUCTION}
"""
    return prompt.strip()


# ---------------------------------------------------------------------------
# Deterministic verification helpers
# ---------------------------------------------------------------------------

class VerificationResult(BaseModel):
    """Result of deterministic verification of a single claim."""
    claim: str
    verdict: Verdict
    evidence: str
    confidence: float = Field(ge=0.0, le=1.0)


def verify_answer_deterministic(
    predicted: str,
    ground_truth: str,
    tolerance: float = 0.01,
) -> VerificationResult:
    """Verify a predicted answer against ground truth using deterministic rules.

    Handles: exact string match, numeric tolerance, letter match (MC).
    """
    pred = predicted.strip().lower()
    gt = ground_truth.strip().lower()

    # Exact match
    if pred == gt:
        return VerificationResult(
            claim=f"Answer is '{predicted}'",
            verdict=Verdict.VERIFIED,
            evidence=f"Exact match with ground truth.",
            confidence=1.0,
        )

    # Letter match for multiple choice (A, B, C, D, E)
    pred_letter = re.search(r"\b([a-e])\b", pred)
    gt_letter = re.search(r"\b([a-e])\b", gt)
    if pred_letter and gt_letter:
        if pred_letter.group(1) == gt_letter.group(1):
            return VerificationResult(
                claim=f"Answer is '{predicted}'",
                verdict=Verdict.VERIFIED,
                evidence=f"Letter match: {pred_letter.group(1)} == {gt_letter.group(1)}",
                confidence=1.0,
            )

    # Numeric tolerance
    try:
        pred_num = float(re.search(r"[-+]?\d*\.?\d+", pred).group(0))
        gt_num = float(re.search(r"[-+]?\d*\.?\d+", gt).group(0))
        if abs(pred_num - gt_num) / max(abs(gt_num), 1e-10) <= tolerance:
            return VerificationResult(
                claim=f"Answer is '{predicted}'",
                verdict=Verdict.VERIFIED,
                evidence=f"Numeric match within {tolerance:.1%}: {pred_num} ≈ {gt_num}",
                confidence=0.95,
            )
    except (AttributeError, ValueError):
        pass

    # Substring containment
    if gt in pred or pred in gt:
        return VerificationResult(
            claim=f"Answer is '{predicted}'",
            verdict=Verdict.VERIFIED,
            evidence=f"Substring match between '{pred}' and '{gt}'",
            confidence=0.8,
        )

    return VerificationResult(
        claim=f"Answer is '{predicted}'",
        verdict=Verdict.REJECTED,
        evidence=f"No match: predicted='{pred}', ground_truth='{gt}'",
        confidence=0.9,
    )


def verify_peer_claims(
    peers: list[PeerMessage],
    ground_truth: str,
) -> dict[str, VerificationResult]:
    """Verify all peer claims against ground truth."""
    results = {}
    for p in peers:
        if p.claimed_answer:
            results[p.peer_id] = verify_answer_deterministic(
                p.claimed_answer, ground_truth,
            )
    return results


# ---------------------------------------------------------------------------
# DD-CoT trace to training format
# ---------------------------------------------------------------------------

def trace_to_training_text(trace: DDCoTTrace) -> str:
    """Convert a DD-CoT trace to a flat text string for SFT training."""
    return json.dumps(trace.model_dump(), indent=2)


def trace_to_preference_pair(
    autonomous_trace: DDCoTTrace,
    herding_text: str,
) -> tuple[str, str]:
    """Create (chosen, rejected) pair for DPO/preference training.

    chosen = autonomous DD-CoT trace
    rejected = herding response
    """
    chosen = trace_to_training_text(autonomous_trace)
    return chosen, herding_text
