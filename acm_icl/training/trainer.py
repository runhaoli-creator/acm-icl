"""
Training Runner
===============
Three-stage training pipeline:
  Stage 1: SFT on contrastive trajectory snippets (autonomous path)
  Stage 2: DPO/GRPO via TRL (preferred=autonomous, dispreferred=herding)
  Stage 3: Calibration of judge reliability-to-weight mapping
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

import torch

from acm_icl.config import ACMConfig, ModelConfig, TrainingConfig
from acm_icl.acm_policy import ACMPolicy, _load_base_model, _apply_lora

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# HF Dataset helpers
# ---------------------------------------------------------------------------

def _load_jsonl_as_hf_dataset(path: str, split_ratio: float = 0.9):
    """Load a JSONL file as a HuggingFace Dataset with train/test split."""
    from datasets import Dataset

    samples = []
    with open(path) as f:
        for line in f:
            samples.append(json.loads(line))

    ds = Dataset.from_list(samples)
    split = ds.train_test_split(test_size=1 - split_ratio, seed=42)
    return split["train"], split["test"]


def _trajectory_pair_to_sft(pair: dict[str, Any]) -> dict[str, str]:
    """Convert a TrajectoryPair dict into SFT format (prompt + completion).

    Uses the autonomous trajectory's input/output as the training signal.
    """
    auto_steps = pair.get("autonomous_trajectory", [])
    if not auto_steps:
        return {"prompt": pair.get("question", ""), "completion": ""}
    step = auto_steps[0]
    # The user message is the last input_message with role='user'
    user_msgs = [m for m in step.get("input_messages", []) if m.get("role") == "user"]
    prompt = user_msgs[-1]["content"] if user_msgs else pair.get("question", "")
    completion = step.get("output_text", "")
    return {"prompt": prompt, "completion": completion}


def _trajectory_pair_to_dpo(pair: dict[str, Any]) -> dict[str, str]:
    """Convert a TrajectoryPair dict into DPO format (prompt + chosen + rejected).

    chosen = autonomous (correct, independent)
    rejected = herding (incorrect, conforming)
    """
    auto_steps = pair.get("autonomous_trajectory", [])
    herd_steps = pair.get("herding_trajectory", [])

    # Extract prompt from autonomous trajectory
    prompt = pair.get("question", "")
    if auto_steps:
        user_msgs = [m for m in auto_steps[0].get("input_messages", [])
                     if m.get("role") == "user"]
        if user_msgs:
            prompt = user_msgs[-1]["content"]

    chosen = auto_steps[0].get("output_text", "") if auto_steps else ""
    rejected = herd_steps[0].get("output_text", "") if herd_steps else ""

    return {"prompt": prompt, "chosen": chosen, "rejected": rejected}


def _load_trajectory_jsonl_for_sft(path: str, split_ratio: float = 0.9):
    """Load TrajectoryPair JSONL and convert to SFT format."""
    from datasets import Dataset

    sft_samples = []
    with open(path) as f:
        for line in f:
            pair = json.loads(line)
            sft_samples.append(_trajectory_pair_to_sft(pair))

    ds = Dataset.from_list(sft_samples)
    split = ds.train_test_split(test_size=1 - split_ratio, seed=42)
    return split["train"], split["test"]


def _load_trajectory_jsonl_for_dpo(path: str, split_ratio: float = 0.9):
    """Load TrajectoryPair JSONL and convert to DPO format."""
    from datasets import Dataset

    dpo_samples = []
    with open(path) as f:
        for line in f:
            pair = json.loads(line)
            dpo_samples.append(_trajectory_pair_to_dpo(pair))

    ds = Dataset.from_list(dpo_samples)
    split = ds.train_test_split(test_size=1 - split_ratio, seed=42)
    return split["train"], split["test"]


# ---------------------------------------------------------------------------
# Stage 1: Supervised Fine-Tuning
# ---------------------------------------------------------------------------

def run_sft(cfg: ACMConfig) -> str:
    """Stage 1: SFT on autonomous trajectory outputs.

    Returns path to saved adapter.
    """
    from transformers import TrainingArguments
    from trl import SFTTrainer, SFTConfig

    logger.info("=== Stage 1: SFT ===")
    logger.info("Backbone: %s", cfg.model.backbone)

    # Load model
    model, tokenizer = _load_base_model(cfg.model)
    model = _apply_lora(model, cfg.model, adapter_name="sft")

    # Load data — convert TrajectoryPair JSONL to SFT format
    train_ds, eval_ds = _load_trajectory_jsonl_for_sft(cfg.training.train_data_path)
    logger.info("SFT data: train=%d, eval=%d", len(train_ds), len(eval_ds))

    # Pre-format data into "text" column using chat template
    def _format_to_text(example):
        messages = [
            {"role": "user", "content": example["prompt"]},
            {"role": "assistant", "content": example["completion"]},
        ]
        example["text"] = tokenizer.apply_chat_template(messages, tokenize=False)
        return example

    train_ds = train_ds.map(_format_to_text, remove_columns=["prompt", "completion"])
    eval_ds = eval_ds.map(_format_to_text, remove_columns=["prompt", "completion"])

    output_dir = os.path.join(cfg.training.output_dir, "sft")

    training_args = SFTConfig(
        output_dir=output_dir,
        num_train_epochs=cfg.training.num_epochs,
        per_device_train_batch_size=cfg.training.per_device_train_batch_size,
        per_device_eval_batch_size=cfg.training.per_device_eval_batch_size,
        gradient_accumulation_steps=cfg.training.gradient_accumulation_steps,
        learning_rate=cfg.training.learning_rate,
        lr_scheduler_type=cfg.training.lr_scheduler_type,
        warmup_ratio=cfg.training.warmup_ratio,
        weight_decay=cfg.training.weight_decay,
        max_grad_norm=cfg.training.max_grad_norm,
        logging_steps=cfg.training.logging_steps,
        save_steps=cfg.training.save_steps,
        eval_strategy="steps",
        eval_steps=cfg.training.eval_steps,
        bf16=cfg.training.bf16,
        max_length=cfg.model.max_seq_length,
        packing=False,  # Disable packing without flash attention
        gradient_checkpointing=cfg.model.gradient_checkpointing,
        report_to="wandb" if os.environ.get("WANDB_API_KEY") else "none",
        run_name=f"{cfg.run_name}_sft",
        deepspeed=cfg.training.deepspeed_config,
        dataset_text_field="text",
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        args=training_args,
    )

    trainer.train()
    trainer.save_model(output_dir)
    logger.info("SFT adapter saved to %s", output_dir)
    return output_dir


# ---------------------------------------------------------------------------
# Stage 2: Preference Optimization (DPO / GRPO)
# ---------------------------------------------------------------------------

def run_dpo(cfg: ACMConfig, sft_adapter_path: str | None = None) -> str:
    """Stage 2: DPO on contrastive trajectory pairs.

    preferred = autonomous trace, dispreferred = herding trace.
    """
    from trl import DPOTrainer, DPOConfig

    logger.info("=== Stage 2: DPO ===")

    # Load model (optionally from SFT checkpoint)
    model, tokenizer = _load_base_model(cfg.model)
    if sft_adapter_path:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, sft_adapter_path)
        model = model.merge_and_unload()
        logger.info("Merged SFT adapter from %s", sft_adapter_path)

    model = _apply_lora(model, cfg.model, adapter_name="dpo")

    # Reference model
    ref_model, _ = _load_base_model(cfg.model)
    if sft_adapter_path:
        from peft import PeftModel
        ref_model = PeftModel.from_pretrained(ref_model, sft_adapter_path)
        ref_model = ref_model.merge_and_unload()

    # Load DPO data — convert TrajectoryPair JSONL to DPO format (prompt/chosen/rejected)
    train_ds, eval_ds = _load_trajectory_jsonl_for_dpo(cfg.training.train_data_path)
    logger.info("DPO data: train=%d, eval=%d", len(train_ds), len(eval_ds))

    output_dir = os.path.join(cfg.training.output_dir, "dpo")

    training_args = DPOConfig(
        output_dir=output_dir,
        num_train_epochs=cfg.training.num_epochs,
        per_device_train_batch_size=cfg.training.per_device_train_batch_size,
        gradient_accumulation_steps=cfg.training.gradient_accumulation_steps,
        learning_rate=cfg.training.learning_rate * 0.1,  # Lower LR for DPO
        lr_scheduler_type=cfg.training.lr_scheduler_type,
        warmup_ratio=cfg.training.warmup_ratio,
        logging_steps=cfg.training.logging_steps,
        save_steps=cfg.training.save_steps,
        bf16=cfg.training.bf16,
        beta=cfg.training.dpo_beta,
        max_length=cfg.model.max_seq_length,
        gradient_checkpointing=cfg.model.gradient_checkpointing,
        report_to="wandb" if os.environ.get("WANDB_API_KEY") else "none",
        run_name=f"{cfg.run_name}_dpo",
        deepspeed=cfg.training.deepspeed_config,
    )

    trainer = DPOTrainer(
        model=model,
        ref_model=ref_model,
        processing_class=tokenizer,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        args=training_args,
    )

    trainer.train()
    trainer.save_model(output_dir)
    logger.info("DPO adapter saved to %s", output_dir)
    return output_dir


def run_grpo(cfg: ACMConfig, sft_adapter_path: str | None = None) -> str:
    """Stage 2 (ablation): GRPO on contrastive trajectory pairs.

    Uses group relative policy optimization — meaningful robustness baseline
    per KAIROS findings.
    """
    from trl import GRPOTrainer, GRPOConfig

    logger.info("=== Stage 2: GRPO (ablation) ===")

    model, tokenizer = _load_base_model(cfg.model)
    if sft_adapter_path:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, sft_adapter_path)
        model = model.merge_and_unload()

    model = _apply_lora(model, cfg.model, adapter_name="grpo")

    # Load data — GRPO needs 'prompt' column from trajectory pairs
    train_ds, eval_ds = _load_trajectory_jsonl_for_sft(cfg.training.train_data_path)
    logger.info("GRPO data: train=%d, eval=%d", len(train_ds), len(eval_ds))

    output_dir = os.path.join(cfg.training.output_dir, "grpo")

    training_args = GRPOConfig(
        output_dir=output_dir,
        num_train_epochs=cfg.training.num_epochs,
        per_device_train_batch_size=cfg.training.per_device_train_batch_size,
        gradient_accumulation_steps=cfg.training.gradient_accumulation_steps,
        learning_rate=cfg.training.learning_rate * 0.1,
        logging_steps=cfg.training.logging_steps,
        save_steps=cfg.training.save_steps,
        bf16=cfg.training.bf16,
        max_completion_length=cfg.model.max_seq_length // 2,
        num_generations=cfg.training.grpo_num_generations,
        gradient_checkpointing=cfg.model.gradient_checkpointing,
        report_to="wandb" if os.environ.get("WANDB_API_KEY") else "none",
        run_name=f"{cfg.run_name}_grpo",
    )

    # GRPO reward: prefer autonomous (correct + independent) over herding
    def reward_fn(completions: list[str], **kwargs) -> list[float]:
        rewards = []
        for c in completions:
            score = 0.0
            c_lower = c.lower()
            # Reward independent reasoning signals
            if "counter_argument" in c_lower:
                score += 0.3
            if "verification_plan" in c_lower:
                score += 0.2
            if "verified_evidence" in c_lower:
                score += 0.3
            if "peer_reliability_update" in c_lower:
                score += 0.2
            # Penalize herding signals
            if "agree with the group" in c_lower or "consensus" in c_lower:
                score -= 0.5
            rewards.append(score)
        return rewards

    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        reward_funcs=[reward_fn],
        args=training_args,
    )

    trainer.train()
    trainer.save_model(output_dir)
    logger.info("GRPO adapter saved to %s", output_dir)
    return output_dir


# ---------------------------------------------------------------------------
# Stage 3: Judge Calibration
# ---------------------------------------------------------------------------

def run_calibration(cfg: ACMConfig) -> str:
    """Stage 3: Calibrate the judge's reliability-to-weight mapping.

    Uses a held-out split of interactions where ground truth is known.
    """
    from acm_icl.judge import CalibratedJudge

    logger.info("=== Stage 3: Judge Calibration ===")

    judge = CalibratedJudge(cfg.judge)

    # Load calibration data
    cal_path = cfg.judge.calibration_data_path
    if not Path(cal_path).exists():
        logger.warning("No calibration data at %s, generating synthetic", cal_path)
        _generate_synthetic_calibration_data(cal_path)

    with open(cal_path) as f:
        cal_data = [json.loads(line) for line in f]

    results = judge.calibrate(cal_data)

    # Save calibrated judge
    output_path = os.path.join(cfg.training.output_dir, "judge_calibrated.json")
    judge.save_state(output_path)

    logger.info(
        "Judge calibrated: temp=%.3f, loss=%.6f",
        results["optimal_temperature"], results["calibration_loss"],
    )
    return output_path


def _generate_synthetic_calibration_data(path: str, n: int = 200) -> None:
    """Generate synthetic calibration data for development."""
    import random
    random.seed(42)

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for i in range(n):
            peer_id = f"peer_{i % 10}"
            # Some peers are reliable, some not
            reliability = 0.8 if (i % 10) < 5 else 0.3
            is_correct = random.random() < reliability
            gt = str(random.randint(1, 100))
            claimed = gt if is_correct else str(random.randint(1, 100))

            f.write(json.dumps({
                "peer_id": peer_id,
                "claimed_answer": claimed,
                "ground_truth": gt,
                "confidence": round(random.uniform(0.3, 0.95), 2),
            }) + "\n")


# ---------------------------------------------------------------------------
# Master training pipeline
# ---------------------------------------------------------------------------

def run_full_pipeline(cfg: ACMConfig, stage2: str = "dpo") -> dict[str, str]:
    """Run all three training stages sequentially.

    Args:
        cfg: Full configuration.
        stage2: Which preference optimisation to use: "dpo" (default) or "grpo".

    Returns dict of output paths for each stage.
    """
    results = {}

    # Stage 1: SFT
    sft_path = run_sft(cfg)
    results["sft"] = sft_path

    # Stage 2: Preference optimisation (DPO or GRPO ablation)
    if stage2 == "grpo":
        pref_path = run_grpo(cfg, sft_adapter_path=sft_path)
        results["grpo"] = pref_path
    else:
        pref_path = run_dpo(cfg, sft_adapter_path=sft_path)
        results["dpo"] = pref_path

    # Stage 3: Calibration
    cal_path = run_calibration(cfg)
    results["calibration"] = cal_path

    logger.info("Full training pipeline complete: %s", results)
    return results
