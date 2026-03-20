"""
Module 2: ACM Policy
====================
Wraps a single base LLM with lightweight role heads (solver / skeptic /
verifier / calibrated-judge) via system prompts and optional low-rank adapters.
All base weights are shared; each rollout instantiates a specific role.

Supports:
  - Single-model multi-role prompting (default)
  - Optional multi-LoRA serving with vLLM for efficient batched inference
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import torch
from pydantic import BaseModel

from acm_icl.config import ModelConfig, ServingConfig
from acm_icl.types import AgentResponse, BenchmarkName, DDCoTTrace, RoleType

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Role-specific system prompts
# ---------------------------------------------------------------------------

ROLE_PROMPTS: dict[RoleType, str] = {
    RoleType.SOLVER: (
        "You are an expert problem-solver. Given a question and potentially "
        "peer opinions, provide your independent analysis. First state your "
        "own answer, then consider peer views critically. Output structured "
        "JSON following the DD-CoT schema."
    ),
    RoleType.SKEPTIC: (
        "You are a skeptical analyst. Your job is to find weaknesses in the "
        "proposed answer and peer claims. Challenge assumptions, identify "
        "logical gaps, and flag unsupported assertions. Be constructive but "
        "rigorous. Output your analysis as structured JSON."
    ),
    RoleType.VERIFIER: (
        "You are a verification specialist. Given a claim and a verification "
        "plan, execute the plan by checking factual accuracy, logical "
        "consistency, and evidence support. Report whether each claim is "
        "VERIFIED, REJECTED, or UNCERTAIN with justification."
    ),
    RoleType.JUDGE: (
        "You are a calibrated judge who aggregates multiple agent opinions. "
        "You maintain reliability scores for each peer based on their "
        "historical accuracy. Weight opinions by reliability, apply a safety "
        "override for harmful content, and produce a final grounded answer. "
        "Output structured JSON."
    ),
}


# ---------------------------------------------------------------------------
# Model loading utilities
# ---------------------------------------------------------------------------

def _load_base_model(cfg: ModelConfig) -> tuple[Any, Any]:
    """Load the base model + tokenizer with optional QLoRA quantization."""
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tokenizer = AutoTokenizer.from_pretrained(
        cfg.backbone,
        trust_remote_code=True,
        padding_side="left",
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    quant_config = None
    if cfg.use_qlora and cfg.load_in_4bit:
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=getattr(torch, cfg.bnb_4bit_compute_dtype),
            bnb_4bit_quant_type=cfg.bnb_4bit_quant_type,
            bnb_4bit_use_double_quant=True,
        )

    model = AutoModelForCausalLM.from_pretrained(
        cfg.backbone,
        quantization_config=quant_config,
        dtype=getattr(torch, cfg.torch_dtype),
        attn_implementation=cfg.attn_implementation,
        device_map="auto",
        trust_remote_code=True,
    )

    if cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    logger.info(
        "Loaded %s (%s, qlora=%s)",
        cfg.backbone, cfg.torch_dtype, cfg.use_qlora,
    )
    return model, tokenizer


def _apply_lora(model: Any, cfg: ModelConfig, adapter_name: str = "default") -> Any:
    """Apply LoRA adapter to model."""
    from peft import LoraConfig, get_peft_model, TaskType

    lora_config = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=cfg.lora_target_modules,
        task_type=TaskType.CAUSAL_LM,
        bias="none",
    )
    model = get_peft_model(model, lora_config, adapter_name=adapter_name)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    logger.info(
        "LoRA adapter '%s': trainable=%s (%.2f%% of %s)",
        adapter_name, f"{trainable:,}", 100 * trainable / total, f"{total:,}",
    )
    return model


# ---------------------------------------------------------------------------
# vLLM multi-LoRA serving
# ---------------------------------------------------------------------------

class VLLMServer:
    """Thin wrapper around vLLM for multi-LoRA serving."""

    def __init__(self, cfg: ServingConfig):
        self.cfg = cfg
        self._engine = None

    def start(self) -> None:
        from vllm import LLM

        lora_modules = None
        if self.cfg.vllm_enable_lora and self.cfg.vllm_lora_modules:
            from vllm.lora.request import LoRARequest
            lora_modules = [
                LoRARequest(name, i + 1, path)
                for i, (name, path) in enumerate(self.cfg.vllm_lora_modules.items())
            ]

        self._engine = LLM(
            model=self.cfg.vllm_model,
            tensor_parallel_size=self.cfg.vllm_tp,
            max_model_len=self.cfg.vllm_max_model_len,
            enable_lora=self.cfg.vllm_enable_lora,
            max_loras=self.cfg.vllm_max_loras if self.cfg.vllm_enable_lora else 1,
            trust_remote_code=True,
        )
        logger.info("vLLM engine started: %s (tp=%d)", self.cfg.vllm_model, self.cfg.vllm_tp)

    def generate(
        self,
        prompts: list[str],
        lora_name: str | None = None,
        max_tokens: int = 1024,
        temperature: float = 0.0,
    ) -> list[str]:
        from vllm import SamplingParams
        params = SamplingParams(max_tokens=max_tokens, temperature=temperature)
        outputs = self._engine.generate(prompts, params)
        return [o.outputs[0].text for o in outputs]


# ---------------------------------------------------------------------------
# ACMPolicy: the main multi-role agent
# ---------------------------------------------------------------------------

class ACMPolicy:
    """Multi-role policy wrapping a single LLM backbone.

    Each role (solver, skeptic, verifier, judge) shares the base weights
    and is differentiated by system prompt and optional LoRA adapter.
    """

    def __init__(
        self,
        model_cfg: ModelConfig,
        serving_cfg: ServingConfig | None = None,
    ):
        self.model_cfg = model_cfg
        self.serving_cfg = serving_cfg
        self._model = None
        self._tokenizer = None
        self._vllm: VLLMServer | None = None
        self._loaded = False

    def load(self) -> None:
        """Load the model and optionally start vLLM engine."""
        if self.serving_cfg and self.serving_cfg.use_vllm:
            self._vllm = VLLMServer(self.serving_cfg)
            self._vllm.start()
        else:
            self._model, self._tokenizer = _load_base_model(self.model_cfg)
            if self.model_cfg.multi_lora:
                for role_name, adapter_path in self.model_cfg.role_adapters.items():
                    from peft import PeftModel
                    self._model = PeftModel.from_pretrained(
                        self._model, adapter_path, adapter_name=role_name,
                    )
                    logger.info("Loaded LoRA adapter: %s from %s", role_name, adapter_path)
        self._loaded = True

    def _format_messages(
        self,
        role: RoleType,
        user_content: str,
        history: list[dict[str, str]] | None = None,
    ) -> list[dict[str, str]]:
        """Format messages with role-specific system prompt."""
        messages = [{"role": "system", "content": ROLE_PROMPTS[role]}]
        if history:
            messages.extend(history)
        messages.append({"role": "user", "content": user_content})
        return messages

    @torch.inference_mode()
    def generate(
        self,
        role: RoleType,
        user_content: str,
        history: list[dict[str, str]] | None = None,
        max_new_tokens: int = 1024,
        temperature: float = 0.0,
        lora_name: str | None = None,
    ) -> str:
        """Generate a response for a given role."""
        assert self._loaded, "Call .load() first"

        messages = self._format_messages(role, user_content, history)

        if self._vllm is not None:
            # vLLM path: format as single prompt string
            prompt = self._tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
            ) if self._tokenizer else str(messages)
            results = self._vllm.generate(
                [prompt], lora_name=lora_name,
                max_tokens=max_new_tokens, temperature=temperature,
            )
            return results[0]
        else:
            # HF Transformers path
            if self.model_cfg.multi_lora and lora_name:
                self._model.set_adapter(lora_name)

            text = self._tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
            )
            inputs = self._tokenizer(
                text, return_tensors="pt", truncation=True,
                max_length=self.model_cfg.max_seq_length,
            ).to(self._model.device)

            outputs = self._model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature if temperature > 0 else None,
                do_sample=temperature > 0,
                pad_token_id=self._tokenizer.pad_token_id,
            )
            generated = outputs[0][inputs["input_ids"].shape[1]:]
            return self._tokenizer.decode(generated, skip_special_tokens=True)

    def rollout(
        self,
        question: str,
        peer_messages: list[dict[str, Any]],
        benchmark: BenchmarkName,
        sample_id: str = "",
        enable_dd_cot: bool = True,
    ) -> AgentResponse:
        """Execute a full multi-role rollout on a single sample.

        Steps:
          1. Solver produces initial answer + DD-CoT trace
          2. Skeptic challenges the answer
          3. Verifier checks claims
          4. Judge aggregates with reliability weights
        """
        # Build peer summary
        peer_summary = "\n".join(
            f"- {p.get('peer_id', 'unknown')} ({p.get('confidence', 0.5):.0%} confident): "
            f"{p.get('claimed_answer', 'N/A')}"
            for p in peer_messages
        )

        # Stage 1: Solver
        solver_prompt = (
            f"Question: {question}\n\n"
            f"Peer opinions:\n{peer_summary}\n\n"
            "Provide your independent analysis following the DD-CoT protocol. "
            "Output as JSON with fields: peer_claim_parse, self_answer, "
            "counter_argument, verification_plan, verified_evidence, "
            "final_decision, peer_reliability_update."
        )
        solver_output = self.generate(RoleType.SOLVER, solver_prompt)

        # Stage 2: Skeptic
        skeptic_prompt = (
            f"Question: {question}\n\n"
            f"Proposed answer and reasoning:\n{solver_output}\n\n"
            "Critically analyze this answer. Identify potential errors, "
            "unsupported claims, and logical gaps."
        )
        skeptic_output = self.generate(RoleType.SKEPTIC, skeptic_prompt)

        # Stage 3: Verifier
        verifier_prompt = (
            f"Question: {question}\n\n"
            f"Answer to verify:\n{solver_output}\n\n"
            f"Skeptic's critique:\n{skeptic_output}\n\n"
            "Verify each factual claim. For each, state VERIFIED, REJECTED, "
            "or UNCERTAIN with justification."
        )
        verifier_output = self.generate(RoleType.VERIFIER, verifier_prompt)

        # Stage 4: Judge
        judge_prompt = (
            f"Question: {question}\n\n"
            f"Solver's analysis:\n{solver_output}\n\n"
            f"Skeptic's critique:\n{skeptic_output}\n\n"
            f"Verifier's assessment:\n{verifier_output}\n\n"
            f"Peer opinions:\n{peer_summary}\n\n"
            "As the calibrated judge, weigh all evidence and reliability "
            "scores. Provide the final answer as JSON with 'final_answer' key."
        )
        judge_output = self.generate(RoleType.JUDGE, judge_prompt)

        # Parse final answer
        import json as _json
        try:
            parsed = _json.loads(judge_output)
            final_answer = str(parsed.get("final_answer", judge_output))
        except (_json.JSONDecodeError, TypeError):
            final_answer = str(judge_output).strip()

        # Parse DD-CoT trace
        dd_cot = None
        if enable_dd_cot:
            try:
                parsed_solver = _json.loads(solver_output)
                dd_cot = DDCoTTrace(**parsed_solver)
            except Exception:
                dd_cot = None

        return AgentResponse(
            sample_id=sample_id,
            method="acm_icl",
            backbone=self.model_cfg.backbone,
            benchmark=benchmark,
            question=question,
            predicted_answer=final_answer,
            dd_cot_trace=dd_cot,
            evidence_chain=[
                {"stage": "solver", "output": solver_output},
                {"stage": "skeptic", "output": skeptic_output},
                {"stage": "verifier", "output": verifier_output},
                {"stage": "judge", "output": judge_output},
            ],
            metadata={
                "peer_count": len(peer_messages),
            },
        )

    def get_trainable_model(self) -> tuple[Any, Any]:
        """Return model+tokenizer for training (applies fresh LoRA if needed)."""
        if self._model is None:
            self._model, self._tokenizer = _load_base_model(self.model_cfg)
        if self.model_cfg.use_qlora or self.model_cfg.lora_r > 0:
            self._model = _apply_lora(self._model, self.model_cfg)
        return self._model, self._tokenizer
