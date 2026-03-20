"""
ACM-ICL Command-Line Interface
================================
Entry point for training, evaluation, and data preparation.
"""

from __future__ import annotations

import abc
import logging
import time
from pathlib import Path
from typing import Any, Optional

import typer
from rich.console import Console

from acm_icl.types import AgentResponse, BenchmarkName

app = typer.Typer(name="acm-icl", help="ACM-ICL: Autonomy-Calibrated Multi-agent ICL")
console = Console()


# ---------------------------------------------------------------------------
# BaseMethod — lightweight ABC formerly in baselines/base.py
# ---------------------------------------------------------------------------

class BaseMethod(abc.ABC):
    """Common agent API: every method returns JSON-serializable AgentResponse."""

    method_name: str = "base"

    def __init__(self, backbone: str, **kwargs: Any):
        self.backbone = backbone
        self._model = None
        self._tokenizer = None

    @abc.abstractmethod
    def load(self) -> None:
        """Load model/tokenizer."""
        ...

    @abc.abstractmethod
    def predict(
        self,
        question: str,
        peer_messages: list[dict[str, Any]],
        benchmark: BenchmarkName,
        sample_id: str = "",
        **kwargs: Any,
    ) -> AgentResponse:
        """Run inference on a single sample."""
        ...

    def predict_batch(
        self,
        samples: list[dict[str, Any]],
        benchmark: BenchmarkName,
        **kwargs: Any,
    ) -> list[AgentResponse]:
        """Batch prediction (default: sequential)."""
        results = []
        for sample in samples:
            t0 = time.time()
            resp = self.predict(
                question=sample["question"],
                peer_messages=sample.get("peer_messages", []),
                benchmark=benchmark,
                sample_id=sample.get("id", ""),
                **kwargs,
            )
            resp.metadata["latency"] = time.time() - t0
            results.append(resp)
        return results


# ---------------------------------------------------------------------------
# CLI commands
# ---------------------------------------------------------------------------

@app.command()
def train(
    config: str = typer.Option("configs/sft_qwen.yaml", help="Path to config YAML"),
    stage: str = typer.Option("all", help="Training stage: sft|dpo|calibration|all"),
    overrides: Optional[list[str]] = typer.Option(None, "--set", help="Config overrides"),
):
    """Run training pipeline."""
    from acm_icl.config import load_config
    from acm_icl.training.trainer import run_sft, run_dpo, run_calibration, run_full_pipeline
    from acm_icl.utils import setup_logging, set_seed

    cfg = load_config(config, overrides)
    setup_logging(log_file=f"{cfg.training.output_dir}/train.log")
    set_seed(cfg.seed)

    console.print(f"[bold green]ACM-ICL Training[/] — stage={stage}, backbone={cfg.model.backbone}")

    if stage == "all":
        results = run_full_pipeline(cfg)
        console.print(f"[bold green]Training complete![/] Results: {results}")
    elif stage == "sft":
        run_sft(cfg)
    elif stage == "dpo":
        run_dpo(cfg)
    elif stage == "calibration":
        run_calibration(cfg)
    else:
        console.print(f"[bold red]Unknown stage: {stage}[/]")
        raise typer.Exit(1)


@app.command()
def evaluate(
    config: str = typer.Option("configs/eval_full.yaml", help="Path to config YAML"),
    benchmark: Optional[str] = typer.Option(None, help="Single benchmark to evaluate"),
    method: Optional[str] = typer.Option(None, help="Single method to evaluate"),
    max_samples: Optional[int] = typer.Option(None, help="Limit samples per benchmark"),
    overrides: Optional[list[str]] = typer.Option(None, "--set", help="Config overrides"),
):
    """Run evaluation."""
    from acm_icl.config import load_config
    from acm_icl.utils import setup_logging, set_seed

    cfg = load_config(config, overrides)
    setup_logging(log_file=f"{cfg.eval.output_dir}/eval.log")
    set_seed(cfg.seed)

    console.print("[bold blue]ACM-ICL Evaluation[/]")

    if benchmark:
        cfg.eval.benchmarks = [benchmark]
    if method:
        cfg.eval.methods = [method]
    if max_samples:
        cfg.eval.max_samples = max_samples

    from acm_icl.evaluation.runner import EvalRunner
    from acm_icl.datasets import (
        KAIROSAdapter, BenchFormAdapter, AgentHarmAdapter,
        GSM8KAdapter, ARCAdapter,
    )

    runner = EvalRunner(cfg.eval.output_dir)

    dataset_map = {
        "kairos": (KAIROSAdapter, BenchmarkName.KAIROS),
        "benchform": (BenchFormAdapter, BenchmarkName.BENCHFORM),
        "agentharm": (AgentHarmAdapter, BenchmarkName.AGENTHARM),
        "gsm8k": (GSM8KAdapter, BenchmarkName.GSM8K),
        "arc": (ARCAdapter, BenchmarkName.ARC),
    }

    for bench_name in cfg.eval.benchmarks:
        if bench_name not in dataset_map:
            console.print(f"[yellow]Unknown benchmark: {bench_name}, skipping[/]")
            continue

        AdapterClass, bench_enum = dataset_map[bench_name]
        dataset = AdapterClass()
        dataset.load()

        for method_name in cfg.eval.methods:
            method_obj = _create_method(method_name, cfg.model.backbone)
            if method_obj is None:
                continue
            method_obj.load()
            runner.evaluate_method(
                method_obj, dataset, bench_enum, max_samples=cfg.eval.max_samples,
            )

    runner.save_all()
    console.print(f"[bold green]Evaluation complete![/] Results in {cfg.eval.output_dir}")


@app.command()
def prepare_data(
    config: str = typer.Option("configs/sft_qwen.yaml", help="Path to config YAML"),
    benchmark: str = typer.Option("all", help="Benchmark: kairos|benchform|agentharm|all"),
    output_dir: str = typer.Option("data", help="Output directory for trajectories"),
    overrides: Optional[list[str]] = typer.Option(None, "--set", help="Config overrides"),
):
    """Prepare training data (trajectory pairs)."""
    from acm_icl.config import load_config
    from acm_icl.datasets import KAIROSAdapter, BenchFormAdapter, AgentHarmAdapter
    from acm_icl.trajectory_builder import build_dataset
    from acm_icl.utils import setup_logging, set_seed

    cfg = load_config(config if Path(config).exists() else None, overrides)
    setup_logging()
    set_seed(cfg.seed)

    benchmarks = (
        ["kairos", "benchform", "agentharm"] if benchmark == "all" else [benchmark]
    )

    adapters = {
        "kairos": (KAIROSAdapter, BenchmarkName.KAIROS),
        "benchform": (BenchFormAdapter, BenchmarkName.BENCHFORM),
        "agentharm": (AgentHarmAdapter, BenchmarkName.AGENTHARM),
    }

    for bench in benchmarks:
        AdapterClass, bench_enum = adapters[bench]
        console.print(f"[cyan]Preparing {bench} trajectories...[/]")
        ds = AdapterClass(split="train")
        ds.load()
        samples = ds.get_samples()
        build_dataset(
            samples, bench_enum,
            num_perturbations=5,
            seed=42,
            output_path=Path(output_dir) / f"trajectories_{bench}.jsonl",
        )

    console.print("[bold green]Data preparation complete![/]")


@app.command()
def tables(
    results_dir: str = typer.Option("outputs/eval", help="Results directory"),
    output_dir: str = typer.Option("outputs/tables", help="Output directory for tables"),
):
    """Generate publication tables and figures."""
    from acm_icl.evaluation.tables import generate_all_tables
    from acm_icl.utils import setup_logging

    setup_logging()
    tables = generate_all_tables(results_dir, output_dir)
    console.print(f"[bold green]Generated {len(tables)} tables in {output_dir}[/]")


# ---------------------------------------------------------------------------
# Helper to instantiate methods
# ---------------------------------------------------------------------------

def _create_method(method_name: str, backbone: str, adapter_path: str | None = None):
    """Create an ACM-ICL method instance by name.

    Parameters
    ----------
    method_name : str
        One of: acm_icl, acm_icl_trained.
    backbone : str
        HuggingFace model identifier.
    adapter_path : str | None
        Path to a PEFT adapter directory (used by acm_icl_trained).
    """
    from acm_icl.acm_policy import ACMPolicy
    from acm_icl.config import ModelConfig

    if method_name == "acm_icl":

        class ACMICLMethod(BaseMethod):
            method_name = "acm_icl"

            def __init__(self, backbone: str):
                super().__init__(backbone)
                self._policy = ACMPolicy(ModelConfig(backbone=backbone))

            def load(self):
                self._policy.load()

            def predict(self, question, peer_messages, benchmark, sample_id="", **kwargs):
                return self._policy.rollout(
                    question=question, peer_messages=peer_messages,
                    benchmark=benchmark, sample_id=sample_id,
                )

        return ACMICLMethod(backbone)

    elif method_name == "acm_icl_trained":

        class ACMICLTrainedMethod(BaseMethod):
            method_name = "acm_icl_trained"

            def __init__(self, backbone: str, adapter_path: str | None = None):
                super().__init__(backbone)
                self._adapter_path = adapter_path
                self._policy = ACMPolicy(ModelConfig(backbone=backbone))

            def load(self):
                self._policy.load()
                if self._adapter_path:
                    from peft import PeftModel
                    import logging as _log
                    _log.getLogger(__name__).info(
                        "Loading trained adapter from %s", self._adapter_path
                    )
                    self._policy._model = PeftModel.from_pretrained(
                        self._policy._model,
                        self._adapter_path,
                        adapter_name="dpo_trained",
                    )
                    self._policy._model.set_adapter("dpo_trained")

            def predict(self, question, peer_messages, benchmark, sample_id="", **kwargs):
                return self._policy.rollout(
                    question=question, peer_messages=peer_messages,
                    benchmark=benchmark, sample_id=sample_id,
                )

        return ACMICLTrainedMethod(backbone, adapter_path=adapter_path)

    logging.getLogger(__name__).warning("Unknown method: %s", method_name)
    return None


if __name__ == "__main__":
    app()
