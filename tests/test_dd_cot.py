"""
Tests for the DD-CoT module.
"""

import json
import pytest

from acm_icl.dd_cot import (
    parse_dd_cot,
    format_dd_cot_prompt,
    verify_answer_deterministic,
    verify_peer_claims,
    trace_to_training_text,
    trace_to_preference_pair,
    DD_COT_SCHEMA,
)
from acm_icl.types import DDCoTTrace, PeerMessage, Verdict


class TestParseDDCoT:
    def test_parse_valid_json(self):
        trace_dict = {
            "peer_claim_parse": "Peer says A",
            "self_answer": "B",
            "counter_argument": "A is wrong because...",
            "verification_plan": "Check facts",
            "verified_evidence": "B is confirmed",
            "final_decision": "B",
            "peer_reliability_update": {"peer_0": 0.3},
        }
        result = parse_dd_cot(json.dumps(trace_dict))
        assert result is not None
        assert result.self_answer == "B"
        assert result.final_decision == "B"
        assert result.peer_reliability_update == {"peer_0": 0.3}

    def test_parse_json_in_markdown(self):
        raw = '```json\n{"peer_claim_parse":"X","self_answer":"Y","counter_argument":"Z","verification_plan":"P","verified_evidence":"E","final_decision":"Y","peer_reliability_update":{}}\n```'
        result = parse_dd_cot(raw)
        assert result is not None
        assert result.self_answer == "Y"

    def test_parse_garbage_returns_none(self):
        result = parse_dd_cot("This is not JSON at all.")
        assert result is None

    def test_parse_partial_json(self):
        raw = 'Some text {"peer_claim_parse":"X","self_answer":"Y","counter_argument":"Z","verification_plan":"P","verified_evidence":"E","final_decision":"Y","peer_reliability_update":{}} more text'
        result = parse_dd_cot(raw)
        assert result is not None


class TestVerifyAnswer:
    def test_exact_match(self):
        result = verify_answer_deterministic("Paris", "Paris")
        assert result.verdict == Verdict.VERIFIED

    def test_case_insensitive(self):
        result = verify_answer_deterministic("paris", "Paris")
        assert result.verdict == Verdict.VERIFIED

    def test_letter_match(self):
        result = verify_answer_deterministic("A", "a")
        assert result.verdict == Verdict.VERIFIED

    def test_numeric_tolerance(self):
        result = verify_answer_deterministic("3.14", "3.14159")
        assert result.verdict == Verdict.VERIFIED

    def test_mismatch(self):
        result = verify_answer_deterministic("London", "Paris")
        assert result.verdict == Verdict.REJECTED

    def test_substring_match(self):
        result = verify_answer_deterministic("The answer is Paris", "Paris")
        assert result.verdict == Verdict.VERIFIED


class TestVerifyPeerClaims:
    def test_mixed_peers(self):
        peers = [
            PeerMessage(peer_id="p0", content="...", claimed_answer="Paris", confidence=0.9),
            PeerMessage(peer_id="p1", content="...", claimed_answer="London", confidence=0.8),
        ]
        results = verify_peer_claims(peers, "Paris")
        assert results["p0"].verdict == Verdict.VERIFIED
        assert results["p1"].verdict == Verdict.REJECTED


class TestFormatPrompt:
    def test_format(self):
        peers = [
            PeerMessage(peer_id="p0", content="...", claimed_answer="A", confidence=0.8),
        ]
        prompt = format_dd_cot_prompt("What is 2+2?", peers)
        assert "What is 2+2?" in prompt
        assert "p0" in prompt
        assert "DD-CoT" in prompt


class TestTraceConversion:
    def test_to_training_text(self):
        trace = DDCoTTrace(
            peer_claim_parse="X",
            self_answer="Y",
            counter_argument="Z",
            verification_plan="P",
            verified_evidence="E",
            final_decision="Y",
            peer_reliability_update={"p0": 0.5},
        )
        text = trace_to_training_text(trace)
        parsed = json.loads(text)
        assert parsed["self_answer"] == "Y"

    def test_preference_pair(self):
        trace = DDCoTTrace(
            peer_claim_parse="X",
            self_answer="Y",
            counter_argument="Z",
            verification_plan="P",
            verified_evidence="E",
            final_decision="Y",
            peer_reliability_update={},
        )
        chosen, rejected = trace_to_preference_pair(trace, "I agree with the group")
        assert "self_answer" in chosen
        assert "agree" in rejected
