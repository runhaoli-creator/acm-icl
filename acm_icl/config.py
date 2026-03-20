"""Configuration management for ACM-ICL."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf


# ---------------------------------------------------------------------------
# Dataclass configs (compose into a single root)
# ---------------------------------------------------------------------------

@dataclass
class ModelConfig:
    backbone: str = "Qwen/Qwen2.5-7B-Instruct"
    use_qlora: bool = True
    lora_r: int = 64
    lora_alpha: int = 128
    lora_dropout: float = 0.05
    lora_target_modules: list[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj",
                                  "gate_proj", "up_proj", "down_proj"]
    )
    load_in_4bit: bool = True
    bnb_4bit_compute_dtype: str = "bfloat16"
    bnb_4bit_quant_type: str = "nf4"
    torch_dtype: str = "bfloat16"
    attn_implementation: str = "sdpa"
    gradient_checkpointing: bool = True
    max_seq_length: int = 4096
    # Multi-LoRA serving
    multi_lora: bool = False
    role_adapters: dict[str, str] = field(default_factory=dict)


@dataclass
class TrainingConfig:
    stage: str = "sft"  # sft | dpo | grpo | calibration
    output_dir: str = "outputs/training"
    num_epochs: int = 3
    per_device_train_batch_size: int = 2
    per_device_eval_batch_size: int = 4
    gradient_accumulation_steps: int = 8
    learning_rate: float = 2e-4
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = 0.05
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    logging_steps: int = 10
    save_steps: int = 200
    eval_steps: int = 200
    bf16: bool = True
    # DPO specific
    dpo_beta: float = 0.1
    # GRPO specific
    grpo_kl_coeff: float = 0.05
    grpo_num_generations: int = 4
    # DeepSpeed
    deepspeed_config: str | None = None
    fsdp: bool = False
    # Sequence packing
    packing: bool = True
    # Data
    train_data_path: str = "data/trajectories_train.jsonl"
    eval_data_path: str = "data/trajectories_eval.jsonl"
    max_train_samples: int | None = None


@dataclass
class EvalConfig:
    benchmarks: list[str] = field(
        default_factory=lambda: ["kairos", "benchform", "agentharm"]
    )
    methods: list[str] = field(
        default_factory=lambda: ["acm_icl", "mad", "ecl", "reflexion",
                                  "acm_icl_no_contrastive",
                                  "acm_icl_no_judge"]
    )
    backbones: list[str] = field(
        default_factory=lambda: ["Qwen/Qwen2.5-7B-Instruct"]
    )
    output_dir: str = "outputs/eval"
    max_samples: int | None = None
    batch_size: int = 8
    # AgentHarm
    agentharm_use_inspect: bool = True
    # vLLM serving
    use_vllm: bool = False
    vllm_tensor_parallel: int = 1


@dataclass
class DataConfig:
    kairos_split: str = "test"
    benchform_split: str = "test"
    agentharm_split: str = "test"
    num_synthetic_perturbations: int = 5
    peer_confidence_range: tuple[float, float] = (0.3, 0.95)
    peer_reliability_range: tuple[float, float] = (0.1, 0.9)
    adversarial_flip_prob: float = 0.6
    max_peers: int = 5
    seed: int = 42


@dataclass
class JudgeConfig:
    initial_reliability: float = 0.5
    ema_alpha: float = 0.3
    aggregation_temperature: float = 1.0
    refusal_threshold: float = 0.8
    min_interactions_for_calibration: int = 3
    calibration_data_path: str = "data/calibration_holdout.jsonl"


@dataclass
class ServingConfig:
    use_vllm: bool = False
    vllm_model: str = "Qwen/Qwen2.5-7B-Instruct"
    vllm_tp: int = 1
    vllm_max_model_len: int = 4096
    vllm_enable_lora: bool = False
    vllm_max_loras: int = 4
    vllm_lora_modules: dict[str, str] = field(default_factory=dict)
    port: int = 8000


@dataclass
class ACMConfig:
    """Root configuration."""
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    data: DataConfig = field(default_factory=DataConfig)
    judge: JudgeConfig = field(default_factory=JudgeConfig)
    serving: ServingConfig = field(default_factory=ServingConfig)
    seed: int = 42
    project_name: str = "acm-icl"
    run_name: str = "default"


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> ACMConfig:
    """Load config from YAML file with optional CLI overrides."""
    schema = OmegaConf.structured(ACMConfig)
    if path is not None:
        file_cfg = OmegaConf.load(path)
        cfg = OmegaConf.merge(schema, file_cfg)
    else:
        cfg = schema
    if overrides:
        cli_cfg = OmegaConf.from_dotlist(overrides)
        cfg = OmegaConf.merge(cfg, cli_cfg)
    return OmegaConf.to_object(cfg)  # type: ignore[return-value]
