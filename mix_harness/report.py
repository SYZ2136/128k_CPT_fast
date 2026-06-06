"""Result aggregation, comparison, and recommendation report."""

import json
import os
import logging
from typing import Dict

from mix_harness.config import ExperimentConfig
from mix_harness.state import ExperimentState

logger = logging.getLogger(__name__)


def generate_report(config: ExperimentConfig, state: ExperimentState) -> str:
    """Generate report files and return path to the markdown report."""
    report_dir = config.experiment.output_dir
    md_path = os.path.join(report_dir, "report.md")
    json_path = os.path.join(report_dir, "report.json")

    # Build JSON report data
    report_data = _build_report_data(config, state)

    # Write JSON report
    with open(json_path, "w") as f:
        json.dump(report_data, f, indent=2, ensure_ascii=False)

    # Write markdown report
    md_content = _build_markdown_report(config, state, report_data)
    with open(md_path, "w") as f:
        f.write(md_content)

    logger.info(f"Report generated: {md_path}")
    logger.info(f"Report data: {json_path}")

    # Print summary to console
    _print_summary(report_data)

    return md_path


def _build_report_data(config: ExperimentConfig, state: ExperimentState) -> dict:
    data = {
        "experiment_name": config.experiment.name,
        "strategy_type": config.strategy.type,
        "datasets": list(config.datasets.keys()),
        "proxy_results": {},
        "full_results": {},
        "helmet_results": {},
        "recommendation": None,
    }

    # Proxy results
    for name, result in state.proxy_results.items():
        data["proxy_results"][name] = {
            "final_loss": result.final_loss,
            "avg_loss": result.avg_loss,
            "perplexity": result.perplexity,
        }

    # Full results
    for name, result in state.full_results.items():
        data["full_results"][name] = {
            "final_loss": result.final_loss,
            "checkpoint_path": result.checkpoint_path,
        }

    # HELMET results
    for name, result in state.helmet_results.items():
        data["helmet_results"][name] = {
            "task_scores": result.task_scores,
            "avg_score": result.avg_score,
        }

    # Recommendation
    if state.helmet_results:
        best = max(state.helmet_results.values(), key=lambda r: r.avg_score)
        data["recommendation"] = {
            "mix_name": best.mix_name,
            "avg_score": best.avg_score,
            "reason": "highest HELMET average score",
        }
    elif state.full_results:
        best = min(state.full_results.values(), key=lambda r: r.final_loss)
        data["recommendation"] = {
            "mix_name": best.mix_name,
            "final_loss": best.final_loss,
            "reason": "lowest full training loss",
        }
    elif state.proxy_results:
        best = min(state.proxy_results.values(), key=lambda r: r.avg_loss)
        data["recommendation"] = {
            "mix_name": best.mix_name,
            "avg_loss": best.avg_loss,
            "reason": "lowest proxy average loss",
        }

    return data


def _build_markdown_report(config: ExperimentConfig, state: ExperimentState, data: dict) -> str:
    lines = []
    lines.append(f"# Data Mix Experiment Report: {config.experiment.name}\n")
    lines.append(f"**Strategy**: {config.strategy.type}")
    lines.append(f"**Datasets**: {', '.join(config.datasets.keys())}")
    lines.append("")

    # Mix configurations
    all_mixes = config.strategy.mixes
    if all_mixes:
        lines.append("## Mix Configurations\n")
        lines.append("| Mix | " + " | ".join(config.datasets.keys()) + " |")
        lines.append("|-----|" + "|".join(["---"] * len(config.datasets)) + "|")
        for mix in all_mixes:
            row = [mix.name]
            for ds in config.datasets:
                row.append(f"{mix.ratios.get(ds, 0.0):.2f}")
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")

    # Proxy results
    if state.proxy_results:
        lines.append("## Stage 1: Proxy Results\n")
        lines.append("| Rank | Mix | Avg Loss | Final Loss | Perplexity |")
        lines.append("|------|-----|----------|------------|------------|")
        sorted_proxy = sorted(state.proxy_results.values(), key=lambda r: r.avg_loss)
        for i, r in enumerate(sorted_proxy):
            lines.append(
                f"| {i+1} | {r.mix_name} | {r.avg_loss:.4f} | "
                f"{r.final_loss:.4f} | {r.perplexity:.2f} |"
            )
        lines.append("")

    # Full training results
    if state.full_results:
        lines.append("## Stage 2: Full Training Results\n")
        lines.append("| Mix | Final Loss | Checkpoint |")
        lines.append("|-----|------------|------------|")
        for name, r in state.full_results.items():
            lines.append(f"| {name} | {r.final_loss:.4f} | {r.checkpoint_path} |")
        lines.append("")

    # HELMET results
    if state.helmet_results:
        all_tasks = set()
        for r in state.helmet_results.values():
            all_tasks.update(r.task_scores.keys())
        all_tasks = sorted(all_tasks)

        lines.append("## Stage 3: HELMET Evaluation\n")
        header = "| Mix | " + " | ".join(all_tasks) + " | **Avg** |"
        sep = "|-----|" + "|".join(["---"] * len(all_tasks)) + "|------|"
        lines.append(header)
        lines.append(sep)
        for name, r in state.helmet_results.items():
            row = [name]
            for task in all_tasks:
                row.append(f"{r.task_scores.get(task, 0.0):.4f}")
            row.append(f"**{r.avg_score:.4f}**")
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")

    # Recommendation
    if data.get("recommendation"):
        rec = data["recommendation"]
        lines.append("## Recommendation\n")
        lines.append(f"**Best mix: `{rec['mix_name']}`**")
        lines.append(f"- Reason: {rec['reason']}")
        for k, v in rec.items():
            if k not in ("mix_name", "reason"):
                lines.append(f"- {k}: {v}")
        lines.append("")

    return "\n".join(lines)


def _print_summary(data: dict):
    print("\n" + "=" * 60)
    print(f"EXPERIMENT REPORT: {data['experiment_name']}")
    print("=" * 60)

    if data["proxy_results"]:
        print("\n--- Proxy Ranking ---")
        sorted_proxy = sorted(data["proxy_results"].items(), key=lambda x: x[1]["avg_loss"])
        for i, (name, m) in enumerate(sorted_proxy):
            print(f"  #{i+1} {name}: avg_loss={m['avg_loss']:.4f}")

    if data["helmet_results"]:
        print("\n--- HELMET Scores ---")
        for name, m in data["helmet_results"].items():
            print(f"  {name}: avg={m['avg_score']:.4f}")

    if data.get("recommendation"):
        rec = data["recommendation"]
        print(f"\n>>> RECOMMENDED MIX: {rec['mix_name']} ({rec['reason']})")

    print("=" * 60)
