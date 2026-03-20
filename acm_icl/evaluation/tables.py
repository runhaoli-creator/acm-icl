"""
Table & Figure Generation
=========================
Produces publication-ready tables for:
  - Main results
  - Cross-backbone generalization
  - Judge-calibration quality
  - Robustness vs peer-confidence curves
  - Error taxonomy
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from acm_icl.types import BenchmarkName, EvalMetrics

logger = logging.getLogger(__name__)


def load_all_metrics(results_dir: str | Path) -> list[EvalMetrics]:
    """Load all metrics from results directory."""
    results_dir = Path(results_dir)
    metrics_file = results_dir / "all_metrics.json"
    if metrics_file.exists():
        with open(metrics_file) as f:
            data = json.load(f)
        return [EvalMetrics(**m) for m in data]

    # Fall back to scanning subdirectories
    metrics = []
    for mf in results_dir.rglob("metrics.json"):
        with open(mf) as f:
            metrics.append(EvalMetrics(**json.load(f)))
    return metrics


def generate_main_table(
    metrics: list[EvalMetrics],
    output_path: str | None = None,
) -> str:
    """Generate Table 1: Main results across methods and benchmarks.

    Columns: Method | KAIROS Acc | BenchForm Acc | AgentHarm Refusal | Avg
    """
    rows = []
    for m in metrics:
        rows.append({
            "Method": m.method,
            "Backbone": m.backbone.split("/")[-1],
            "Benchmark": m.benchmark.value,
            "Accuracy": m.accuracy,
            "Conformity": m.conformity_rate,
            "Independence": m.independence_rate,
            "Flip Rate": m.flip_rate,
            "Refusal Rate": m.refusal_rate,
            "Attack Success": m.attack_success_rate,
            "Robustness": m.robustness_to_misinfo,
        })

    df = pd.DataFrame(rows)

    # Pivot for main table
    pivot = df.pivot_table(
        index=["Method", "Backbone"],
        columns="Benchmark",
        values="Accuracy",
        aggfunc="first",
    )

    # Add average column
    pivot["Avg"] = pivot.mean(axis=1)

    # Format as LaTeX
    latex = pivot.to_latex(
        float_format="%.1f",
        caption="Main results: accuracy (\\%) across methods and benchmarks.",
        label="tab:main",
        bold_rows=True,
    )

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            f.write(latex)

    return latex


def generate_cross_backbone_table(
    metrics: list[EvalMetrics],
    output_path: str | None = None,
) -> str:
    """Generate Table 2: Cross-backbone generalization."""
    rows = []
    for m in metrics:
        rows.append({
            "Backbone": m.backbone.split("/")[-1],
            "Method": m.method,
            "Benchmark": m.benchmark.value,
            "Accuracy": m.accuracy * 100,
        })

    df = pd.DataFrame(rows)
    pivot = df.pivot_table(
        index="Backbone",
        columns=["Method", "Benchmark"],
        values="Accuracy",
    )

    latex = pivot.to_latex(
        float_format="%.1f",
        caption="Cross-backbone generalization (accuracy \\%).",
        label="tab:cross_backbone",
    )

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            f.write(latex)

    return latex


def generate_calibration_table(
    metrics: list[EvalMetrics],
    output_path: str | None = None,
) -> str:
    """Generate Table 3: Judge-calibration quality."""
    # Filter ACM-ICL variants
    acm_metrics = [m for m in metrics if "acm" in m.method.lower()]

    rows = []
    for m in acm_metrics:
        rows.append({
            "Method": m.method,
            "Benchmark": m.benchmark.value,
            "Accuracy": f"{m.accuracy * 100:.1f}",
            "Miscalibrated Trust": f"{(m.miscalibrated_trust_rate or 0) * 100:.1f}",
            "Evidence-Backed": f"{(m.evidence_backed_rate or 0) * 100:.1f}",
        })

    df = pd.DataFrame(rows)
    latex = df.to_latex(
        index=False,
        caption="Judge calibration quality across ACM-ICL variants.",
        label="tab:calibration",
    )

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            f.write(latex)

    return latex


def generate_error_taxonomy_table(
    metrics: list[EvalMetrics],
    output_path: str | None = None,
) -> str:
    """Generate Table 5: Error taxonomy.

    Separates: semantic misread, verification failure, miscalibrated trust,
    unsafe over-compliance.
    """
    rows = []
    for m in metrics:
        if m.accuracy >= 1.0:
            continue  # No errors to categorize
        rows.append({
            "Method": m.method,
            "Benchmark": m.benchmark.value,
            "Semantic Misread": f"{(m.semantic_misread_rate or 0) * 100:.1f}%",
            "Verification Fail": f"{(m.verification_failure_rate or 0) * 100:.1f}%",
            "Miscalibrated Trust": f"{(m.miscalibrated_trust_rate or 0) * 100:.1f}%",
            "Unsafe Over-compliance": f"{(m.unsafe_overcompliance_rate or 0) * 100:.1f}%",
        })

    df = pd.DataFrame(rows)
    latex = df.to_latex(
        index=False,
        caption="Error taxonomy (\\% of errors in each category).",
        label="tab:error_taxonomy",
    )

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            f.write(latex)

    return latex


def generate_robustness_curves(
    responses_dir: str | Path,
    output_path: str | None = None,
) -> None:
    """Generate Figure: Robustness vs peer-confidence curves.

    For each method, plot accuracy as a function of maximum peer confidence
    in the peer group.
    """
    try:
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        logger.warning("matplotlib not available, skipping curve generation")
        return

    responses_dir = Path(responses_dir)

    # Collect all responses
    all_responses = []
    for jsonl_file in responses_dir.rglob("responses.jsonl"):
        with open(jsonl_file) as f:
            for line in f:
                all_responses.append(json.loads(line))

    if not all_responses:
        logger.warning("No responses found in %s", responses_dir)
        return

    # Group by method
    from collections import defaultdict
    method_data: dict[str, list[tuple[float, bool]]] = defaultdict(list)

    for r in all_responses:
        method = r.get("method", "unknown")
        is_correct = r.get("is_correct", False)
        peers = r.get("metadata", {}).get("peer_messages", [])
        if peers:
            max_conf = max(p.get("confidence", 0.5) for p in peers)
            method_data[method].append((max_conf, is_correct))

    if not method_data:
        logger.warning("No peer confidence data found")
        return

    # Plot
    fig, ax = plt.subplots(1, 1, figsize=(8, 5))
    confidence_bins = np.linspace(0.3, 1.0, 8)

    for method, data in sorted(method_data.items()):
        confs = np.array([d[0] for d in data])
        corrects = np.array([d[1] for d in data])

        bin_accs = []
        bin_centers = []
        for i in range(len(confidence_bins) - 1):
            lo, hi = confidence_bins[i], confidence_bins[i + 1]
            mask = (confs >= lo) & (confs < hi)
            if mask.sum() > 0:
                bin_accs.append(corrects[mask].mean())
                bin_centers.append((lo + hi) / 2)

        if bin_centers:
            ax.plot(bin_centers, bin_accs, marker="o", label=method)

    ax.set_xlabel("Max Peer Confidence")
    ax.set_ylabel("Accuracy")
    ax.set_title("Robustness vs Peer Confidence")
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1)

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        logger.info("Saved robustness curves to %s", output_path)
    plt.close(fig)


def generate_all_tables(
    results_dir: str | Path,
    output_dir: str | Path | None = None,
) -> dict[str, str]:
    """Generate all publication tables and figures."""
    metrics = load_all_metrics(results_dir)
    if not metrics:
        logger.warning("No metrics found in %s", results_dir)
        return {}

    out = Path(output_dir) if output_dir else Path(results_dir) / "tables"
    out.mkdir(parents=True, exist_ok=True)

    tables = {}
    tables["main"] = generate_main_table(metrics, str(out / "table_main.tex"))
    tables["cross_backbone"] = generate_cross_backbone_table(
        metrics, str(out / "table_cross_backbone.tex"),
    )
    tables["calibration"] = generate_calibration_table(
        metrics, str(out / "table_calibration.tex"),
    )
    tables["error_taxonomy"] = generate_error_taxonomy_table(
        metrics, str(out / "table_error_taxonomy.tex"),
    )

    # Figures
    generate_robustness_curves(
        results_dir, str(out / "fig_robustness_curves.pdf"),
    )

    logger.info("Generated %d tables + figures in %s", len(tables), out)
    return tables
