"""
vLLM Multi-LoRA Serving
=======================
Efficient batched inference with vLLM, supporting multiple LoRA adapters
for different roles (solver, skeptic, verifier, judge) on a single base model.
"""

from __future__ import annotations

import logging
from typing import Any

from acm_icl.config import ServingConfig
from acm_icl.types import RoleType

logger = logging.getLogger(__name__)


class MultiLoRAServer:
    """vLLM server with multi-LoRA support for ACM-ICL roles.

    Loads a single base model and up to 4 LoRA adapters (one per role).
    Routes requests to the appropriate adapter based on role.
    """

    def __init__(self, cfg: ServingConfig):
        self.cfg = cfg
        self._engine = None
        self._lora_requests: dict[str, Any] = {}

    def start(self) -> None:
        """Initialize vLLM engine with multi-LoRA support."""
        try:
            from vllm import LLM
        except ImportError:
            raise RuntimeError(
                "vLLM is required for multi-LoRA serving. "
                "Install with: pip install vllm"
            )

        self._engine = LLM(
            model=self.cfg.vllm_model,
            tensor_parallel_size=self.cfg.vllm_tp,
            max_model_len=self.cfg.vllm_max_model_len,
            enable_lora=self.cfg.vllm_enable_lora,
            max_loras=self.cfg.vllm_max_loras,
            trust_remote_code=True,
            dtype="bfloat16",
        )

        # Register LoRA adapters
        if self.cfg.vllm_enable_lora and self.cfg.vllm_lora_modules:
            from vllm.lora.request import LoRARequest

            for i, (name, path) in enumerate(self.cfg.vllm_lora_modules.items()):
                self._lora_requests[name] = LoRARequest(name, i + 1, path)
                logger.info("Registered LoRA adapter: %s -> %s", name, path)

        logger.info(
            "vLLM engine started: %s (tp=%d, lora=%s, max_loras=%d)",
            self.cfg.vllm_model, self.cfg.vllm_tp,
            self.cfg.vllm_enable_lora, self.cfg.vllm_max_loras,
        )

    def generate(
        self,
        prompts: list[str],
        role: RoleType | None = None,
        max_tokens: int = 1024,
        temperature: float = 0.0,
    ) -> list[str]:
        """Generate responses for a batch of prompts.

        If role is specified and a LoRA adapter is registered for it,
        uses that adapter.
        """
        from vllm import SamplingParams

        params = SamplingParams(
            max_tokens=max_tokens,
            temperature=temperature,
        )

        lora_request = None
        if role and role.value in self._lora_requests:
            lora_request = self._lora_requests[role.value]

        outputs = self._engine.generate(
            prompts, params, lora_request=lora_request,
        )
        return [o.outputs[0].text for o in outputs]

    def generate_multi_role(
        self,
        prompt_role_pairs: list[tuple[str, RoleType]],
        max_tokens: int = 1024,
        temperature: float = 0.0,
    ) -> list[str]:
        """Generate responses for prompts with different roles.

        Groups prompts by role for efficient batching.
        """
        from collections import defaultdict

        # Group by role
        role_groups: dict[RoleType, list[tuple[int, str]]] = defaultdict(list)
        for i, (prompt, role) in enumerate(prompt_role_pairs):
            role_groups[role].append((i, prompt))

        # Generate per role
        results: dict[int, str] = {}
        for role, indexed_prompts in role_groups.items():
            indices = [ip[0] for ip in indexed_prompts]
            prompts = [ip[1] for ip in indexed_prompts]
            outputs = self.generate(prompts, role=role, max_tokens=max_tokens,
                                     temperature=temperature)
            for idx, output in zip(indices, outputs):
                results[idx] = output

        # Return in original order
        return [results[i] for i in range(len(prompt_role_pairs))]

    def stop(self) -> None:
        """Cleanup."""
        self._engine = None
        logger.info("vLLM engine stopped")
