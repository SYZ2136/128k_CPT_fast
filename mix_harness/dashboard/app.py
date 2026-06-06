"""Gradio-based dashboard for ProLong data mixing experiments.

Usage:
    python -m mix_harness.dashboard.app
    # or
    python mix_harness/dashboard/app.py
"""

import json
import math
import os
import sys
import subprocess

import gradio as gr
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# Ensure project root is importable
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from mix_harness.dashboard.data_backend import (
    scan_mds_datasets,
    list_experiments,
    list_training_runs,
    load_all_checkpoints_log,
    list_configs,
    load_config_yaml,
    load_experiment_state,
)

# Theme
THEME = gr.themes.Soft(
    primary_hue="blue",
    secondary_hue="slate",
    neutral_hue="slate",
)


# ===================================================================
# Tab 1: Experiment Dashboard
# ===================================================================

def build_experiment_dashboard_data():
    """Build summary data for the experiment dashboard."""
    experiments = list_experiments()
    runs = list_training_runs()

    # Also scan experiment subdirectories for training logs
    exp_dir = os.path.join(PROJECT_ROOT, "experiments")
    exp_runs = []
    if os.path.isdir(exp_dir):
        for exp_name in os.listdir(exp_dir):
            for stage in ["proxy", "full"]:
                stage_dir = os.path.join(exp_dir, exp_name, stage)
                if not os.path.isdir(stage_dir):
                    continue
                for mix_name in os.listdir(stage_dir):
                    mix_dir = os.path.join(stage_dir, mix_name)
                    if os.path.isdir(mix_dir):
                        # Check for checkpoints
                        for entry in os.listdir(mix_dir):
                            if entry.startswith("checkpoint-"):
                                exp_runs.append({
                                    "name": f"{exp_name}/{stage}/{mix_name}",
                                    "run_dir": mix_dir,
                                    "latest_checkpoint": os.path.join(mix_dir, entry),
                                    "latest_step": int(entry.split("-")[1]) if "-" in entry else 0,
                                })
                                break

    return experiments, runs, exp_runs


def render_experiment_table():
    """Render the experiments overview as a Dataframe."""
    experiments, runs, exp_runs = build_experiment_dashboard_data()

    if not experiments and not runs:
        return (
            "**No experiments found yet.**\n\n"
            "Run `python -m mix_harness.cli run --config configs/example_grid_search.yaml` to start.",
            None,
        )

    # Build summary markdown
    md_parts = []
    md_parts.append(f"### Experiments: {len(experiments)} | Training Runs: {len(runs)}")

    # Build table data
    rows = []
    for exp in experiments:
        state = exp.get("state", {})
        total_mixes = (
            exp["proxy_done"] + exp["full_done"] + exp["helmet_done"]
        )
        rows.append([
            exp["name"],
            exp["current_stage"],
            f"{exp['proxy_done']} done",
            f"{exp['full_done']} done",
            f"{exp['helmet_done']} done",
            "Active" if exp["current_stage"] != "done" else "Complete",
        ])

    for run in runs:
        rows.append([
            run["name"],
            f"step {run['latest_step']}",
            "-",
            f"{run['num_checkpoints']} ckpts",
            "-",
            "Historical",
        ])

    headers = ["Name", "Stage", "Proxy", "Full", "HELMET", "Status"]
    md = "\n".join(md_parts)
    return md, rows if rows else None


def get_experiment_progress_chart():
    """Create a progress chart for all experiments."""
    experiments = list_experiments()
    if not experiments:
        fig = go.Figure()
        fig.add_annotation(text="No experiments found", xref="paper", yref="paper",
                          x=0.5, y=0.5, showarrow=False, font=dict(size=20, color="gray"))
        fig.update_layout(height=300)
        return fig

    names = []
    proxy_counts = []
    full_counts = []
    helmet_counts = []

    for exp in experiments:
        names.append(exp["name"])
        proxy_counts.append(exp["proxy_done"])
        full_counts.append(exp["full_done"])
        helmet_counts.append(exp["helmet_done"])

    fig = go.Figure(data=[
        go.Bar(name="Proxy", x=names, y=proxy_counts, marker_color="#3b82f6"),
        go.Bar(name="Full", x=names, y=full_counts, marker_color="#10b981"),
        go.Bar(name="HELMET", x=names, y=helmet_counts, marker_color="#f59e0b"),
    ])
    fig.update_layout(
        barmode="group",
        title="Experiment Progress",
        xaxis_title="Experiment",
        yaxis_title="Completed Mixes",
        height=350,
        margin=dict(l=40, r=20, t=50, b=40),
    )
    return fig


# ===================================================================
# Tab 2: Mix Ratio Visualization
# ===================================================================

def get_config_choices():
    """Get list of available config files."""
    configs = list_configs()
    return [c["name"] for c in configs]


def render_mix_ratios(config_name):
    """Render pie charts for each mix in a config."""
    configs = list_configs()
    config_path = None
    for c in configs:
        if c["name"] == config_name:
            config_path = c["path"]
            break
    if not config_path:
        fig = go.Figure()
        fig.add_annotation(text="Select a config file", xref="paper", yref="paper",
                          x=0.5, y=0.5, showarrow=False, font=dict(size=16, color="gray"))
        return fig, "No config selected"

    cfg = load_config_yaml(config_path)
    strategy = cfg.get("strategy", {})
    mixes = strategy.get("mixes", [])
    initial_mix = strategy.get("initial_mix")

    if initial_mix and not mixes:
        mixes = [{"name": "initial", "ratios": initial_mix}]

    if not mixes:
        fig = go.Figure()
        fig.add_annotation(text="No mixes defined in config", xref="paper", yref="paper",
                          x=0.5, y=0.5, showarrow=False, font=dict(size=16, color="gray"))
        return fig, json.dumps(cfg.get("strategy", {}), indent=2, ensure_ascii=False)

    n_mixes = len(mixes)
    cols = min(n_mixes, 3)
    rows = math.ceil(n_mixes / cols)

    fig = make_subplots(
        rows=rows, cols=cols,
        subplot_titles=[m["name"] for m in mixes],
        specs=[[{"type": "pie"} for _ in range(cols)] for _ in range(rows)],
    )

    colors = px.colors.qualitative.Set2

    for idx, mix in enumerate(mixes):
        ratios = mix.get("ratios", {})
        row = idx // cols + 1
        col = idx % cols + 1
        fig.add_trace(
            go.Pie(
                labels=list(ratios.keys()),
                values=list(ratios.values()),
                name=mix["name"],
                textinfo="label+percent",
                marker=dict(colors=colors[:len(ratios)]),
                hole=0.3,
            ),
            row=row, col=col,
        )

    fig.update_layout(
        height=350 * rows,
        title=f"Data Mix Ratios — {config_name}",
        showlegend=True,
        margin=dict(l=20, r=20, t=60, b=20),
    )

    info = (
        f"**Strategy**: {strategy.get('type', 'unknown')}\n\n"
        f"**Mixes**: {n_mixes}\n\n"
        f"**Datasets**: {', '.join(cfg.get('datasets', {}).keys())}"
    )
    return fig, info


def render_mix_comparison_bar(config_name):
    """Render a stacked bar chart comparing all mixes in a config."""
    configs = list_configs()
    config_path = None
    for c in configs:
        if c["name"] == config_name:
            config_path = c["path"]
            break
    if not config_path:
        return go.Figure()

    cfg = load_config_yaml(config_path)
    strategy = cfg.get("strategy", {})
    mixes = strategy.get("mixes", [])
    initial_mix = strategy.get("initial_mix")
    if initial_mix and not mixes:
        mixes = [{"name": "initial", "ratios": initial_mix}]
    if not mixes:
        return go.Figure()

    # Collect all dataset names
    all_datasets = set()
    for mix in mixes:
        all_datasets.update(mix.get("ratios", {}).keys())
    all_datasets = sorted(all_datasets)

    colors = px.colors.qualitative.Set2

    fig = go.Figure()
    for i, ds in enumerate(all_datasets):
        fig.add_trace(go.Bar(
            name=ds,
            x=[m["name"] for m in mixes],
            y=[m.get("ratios", {}).get(ds, 0) for m in mixes],
            marker_color=colors[i % len(colors)],
        ))

    fig.update_layout(
        barmode="stack",
        title=f"Mix Comparison — {config_name}",
        xaxis_title="Mix",
        yaxis_title="Proportion",
        yaxis=dict(range=[0, 1.05]),
        height=400,
        margin=dict(l=40, r=20, t=50, b=40),
    )
    return fig


# ===================================================================
# Tab 3: Training Monitor
# ===================================================================

def get_run_choices():
    """Get available training runs for monitoring."""
    runs = list_training_runs()
    choices = [r["name"] for r in runs]

    # Also scan experiments
    exp_dir = os.path.join(PROJECT_ROOT, "experiments")
    if os.path.isdir(exp_dir):
        for exp_name in sorted(os.listdir(exp_dir)):
            for stage in ["proxy", "full"]:
                stage_dir = os.path.join(exp_dir, exp_name, stage)
                if not os.path.isdir(stage_dir):
                    continue
                for mix_name in sorted(os.listdir(stage_dir)):
                    mix_dir = os.path.join(stage_dir, mix_name)
                    if os.path.isdir(mix_dir):
                        has_ckpt = any(e.startswith("checkpoint-") for e in os.listdir(mix_dir))
                        if has_ckpt:
                            choices.append(f"exp:{exp_name}/{stage}/{mix_name}")
    return choices


def resolve_run_dir(run_name: str) -> str:
    """Resolve a run name to a directory path."""
    if run_name.startswith("exp:"):
        return os.path.join(PROJECT_ROOT, "experiments", run_name[4:])
    return os.path.join(PROJECT_ROOT, "checkpoints", run_name)


def render_loss_curve(selected_runs):
    """Render loss curves for selected training runs."""
    if not selected_runs:
        fig = go.Figure()
        fig.add_annotation(text="Select training runs to compare", xref="paper", yref="paper",
                          x=0.5, y=0.5, showarrow=False, font=dict(size=16, color="gray"))
        fig.update_layout(height=400)
        return fig, ""

    fig = go.Figure()
    stats_parts = []

    for run_name in selected_runs:
        run_dir = resolve_run_dir(run_name)
        log_history = load_all_checkpoints_log(run_dir)
        if not log_history:
            continue

        loss_entries = [e for e in log_history if "loss" in e and "step" in e]
        if not loss_entries:
            continue

        steps = [e["step"] for e in loss_entries]
        losses = [e["loss"] for e in loss_entries]

        # Short display name
        display_name = run_name.split("/")[-1] if "/" in run_name else run_name[:50]

        fig.add_trace(go.Scatter(
            x=steps, y=losses,
            mode="lines",
            name=display_name,
            line=dict(width=1.5),
        ))

        # Stats
        final_loss = losses[-1]
        min_loss = min(losses)
        avg_loss_50 = sum(losses[-50:]) / len(losses[-50:]) if len(losses) >= 50 else sum(losses) / len(losses)
        stats_parts.append(
            f"**{display_name}**: final={final_loss:.4f}, min={min_loss:.4f}, "
            f"avg_last50={avg_loss_50:.4f}, steps={steps[-1]}"
        )

    fig.update_layout(
        title="Training Loss Curves",
        xaxis_title="Step",
        yaxis_title="Loss",
        height=450,
        margin=dict(l=40, r=20, t=50, b=40),
        hovermode="x unified",
    )

    stats_md = "\n\n".join(stats_parts) if stats_parts else "No data"
    return fig, stats_md


def render_throughput_chart(selected_runs):
    """Render throughput chart for selected runs."""
    if not selected_runs:
        fig = go.Figure()
        fig.update_layout(height=350)
        return fig

    fig = go.Figure()
    for run_name in selected_runs:
        run_dir = resolve_run_dir(run_name)
        log_history = load_all_checkpoints_log(run_dir)
        if not log_history:
            continue

        tp_entries = [e for e in log_history if "train_tokens_per_second" in e and "step" in e]
        if not tp_entries:
            continue

        steps = [e["step"] for e in tp_entries]
        tps = [e["train_tokens_per_second"] / 1000 for e in tp_entries]  # K tokens/s
        display_name = run_name.split("/")[-1] if "/" in run_name else run_name[:50]

        fig.add_trace(go.Scatter(
            x=steps, y=tps,
            mode="lines",
            name=display_name,
        ))

    fig.update_layout(
        title="Training Throughput",
        xaxis_title="Step",
        yaxis_title="Throughput (K tokens/s)",
        height=350,
        margin=dict(l=40, r=20, t=50, b=40),
    )
    return fig


def render_lr_chart(selected_runs):
    """Render learning rate schedule chart."""
    if not selected_runs:
        fig = go.Figure()
        fig.update_layout(height=350)
        return fig

    fig = go.Figure()
    for run_name in selected_runs:
        run_dir = resolve_run_dir(run_name)
        log_history = load_all_checkpoints_log(run_dir)
        if not log_history:
            continue

        lr_entries = [e for e in log_history if "learning_rate" in e and "step" in e]
        if not lr_entries:
            continue

        steps = [e["step"] for e in lr_entries]
        lrs = [e["learning_rate"] for e in lr_entries]
        display_name = run_name.split("/")[-1] if "/" in run_name else run_name[:50]

        fig.add_trace(go.Scatter(
            x=steps, y=lrs,
            mode="lines",
            name=display_name,
        ))

    fig.update_layout(
        title="Learning Rate Schedule",
        xaxis_title="Step",
        yaxis_title="Learning Rate",
        height=350,
        margin=dict(l=40, r=20, t=50, b=40),
    )
    return fig


# ===================================================================
# Tab 4: Evaluation Results
# ===================================================================

def render_helmet_results():
    """Render HELMET evaluation results comparison."""
    experiments = list_experiments()
    has_helmet = [e for e in experiments if e["helmet_done"] > 0]

    if not has_helmet:
        fig = go.Figure()
        fig.add_annotation(
            text="No HELMET evaluation results found.\n\nRun full experiments first.",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False, font=dict(size=16, color="gray"),
        )
        fig.update_layout(height=400)
        return fig, "No HELMET results yet.", None

    # Aggregate across experiments
    all_results = []
    for exp in has_helmet:
        state = exp.get("state", {})
        helmet_results = state.get("helmet_results", {})
        for mix_name, result in helmet_results.items():
            task_scores = result.get("task_scores", {})
            all_results.append({
                "experiment": exp["name"],
                "mix": mix_name,
                "task_scores": task_scores,
                "avg_score": result.get("avg_score", 0),
            })

    if not all_results:
        fig = go.Figure()
        fig.update_layout(height=400)
        return fig, "No results to display", None

    # Radar chart for task scores
    tasks = set()
    for r in all_results:
        tasks.update(r["task_scores"].keys())
    tasks = sorted(tasks)

    fig = go.Figure()
    for r in all_results:
        label = f"{r['experiment']}/{r['mix']}"
        values = [r["task_scores"].get(t, 0) for t in tasks]
        values.append(values[0])  # Close the radar
        fig.add_trace(go.Scatterpolar(
            r=values,
            theta=list(tasks) + [tasks[0]],
            fill="toself",
            name=label,
            opacity=0.6,
        ))

    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
        title="HELMET Task Scores Radar",
        height=500,
        margin=dict(l=60, r=60, t=60, b=40),
    )

    # Ranking table
    ranking = sorted(all_results, key=lambda x: x["avg_score"], reverse=True)
    ranking_rows = []
    for i, r in enumerate(ranking):
        ranking_rows.append([
            i + 1,
            r["experiment"],
            r["mix"],
            f"{r['avg_score']:.4f}",
            ", ".join(f"{t}={r['task_scores'].get(t, 0):.3f}" for t in tasks),
        ])

    # Recommendation
    if ranking:
        best = ranking[0]
        rec_md = (
            f"### Recommended Mix\n\n"
            f"**{best['mix']}** (from experiment *{best['experiment']}*)\n\n"
            f"Average HELMET Score: **{best['avg_score']:.4f}**"
        )
    else:
        rec_md = "No recommendation available."

    return fig, rec_md, ranking_rows


def render_proxy_ranking():
    """Render proxy (Stage 1) results ranking."""
    experiments = list_experiments()
    has_proxy = [e for e in experiments if e["proxy_done"] > 0]

    if not has_proxy:
        fig = go.Figure()
        fig.add_annotation(
            text="No proxy results found.\n\nRun experiments to see proxy rankings.",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False, font=dict(size=16, color="gray"),
        )
        fig.update_layout(height=350)
        return fig, "No proxy results."

    # Aggregate
    all_proxy = []
    for exp in has_proxy:
        state = exp.get("state", {})
        proxy_results = state.get("proxy_results", {})
        for mix_name, result in proxy_results.items():
            metrics = result.get("metrics", {})
            all_proxy.append({
                "experiment": exp["name"],
                "mix": mix_name,
                "final_loss": metrics.get("final_loss", float("inf")),
                "avg_loss": metrics.get("avg_loss", float("inf")),
                "perplexity": metrics.get("perplexity", float("inf")),
            })

    # Sort by avg_loss
    all_proxy.sort(key=lambda x: x["avg_loss"])

    # Bar chart
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=[f"{r['experiment']}/{r['mix']}" for r in all_proxy],
        y=[r["avg_loss"] for r in all_proxy],
        marker_color=["#3b82f6" if i < 3 else "#94a3b8" for i in range(len(all_proxy))],
        text=[f"{r['avg_loss']:.4f}" for r in all_proxy],
        textposition="outside",
    ))
    fig.update_layout(
        title="Proxy Ranking (Average Loss, lower is better)",
        xaxis_title="Mix",
        yaxis_title="Average Loss",
        height=400,
        margin=dict(l=40, r=20, t=50, b=100),
        xaxis_tickangle=-30,
    )

    # Summary
    summary_parts = ["### Proxy Results Ranking\n"]
    for i, r in enumerate(all_proxy):
        marker = " **<-- TOP**" if i < 3 else ""
        summary_parts.append(
            f"{i+1}. **{r['mix']}** ({r['experiment']}): "
            f"loss={r['final_loss']:.4f}, avg={r['avg_loss']:.4f}, "
            f"ppl={r['perplexity']:.2f}{marker}"
        )

    return fig, "\n".join(summary_parts)


# ===================================================================
# Create New Experiment (interactive)
# ===================================================================

def create_experiment_from_ui(
    exp_name, strategy_type, datasets_selected, max_proxy_steps, max_full_steps,
    top_n, ratio_text,
):
    """Create a YAML config and optionally launch an experiment from the UI."""
    import yaml

    if not exp_name:
        return "Please enter an experiment name.", ""

    if not datasets_selected:
        return "Please select at least 2 datasets.", ""

    # Parse ratio text
    mixes = []
    try:
        for block in ratio_text.strip().split("\n\n"):
            lines = block.strip().split("\n")
            if not lines:
                continue
            mix_name = lines[0].strip().rstrip(":")
            ratios = {}
            for line in lines[1:]:
                line = line.strip()
                if ":" in line:
                    ds, val = line.split(":", 1)
                    ratios[ds.strip()] = float(val.strip())
            if mix_name and ratios:
                mixes.append({"name": mix_name, "ratios": ratios})
    except Exception as e:
        return f"Error parsing ratios: {e}", ""

    if not mixes and strategy_type == "grid":
        return "Please define at least one mix ratio.", ""

    # Build config dict
    all_datasets = scan_mds_datasets()
    ds_map = {}
    for ds in all_datasets:
        short_name = os.path.basename(ds["abs_path"])
        if short_name in datasets_selected:
            alias = short_name.replace("-", "_")[:30]
            ds_map[alias] = ds["path"]

    config = {
        "experiment": {
            "name": exp_name,
            "output_dir": f"experiments/{exp_name}",
        },
        "model": {
            "model_name_or_path": "models/Meta-Llama-3-8B-Instruct",
            "tokenizer_name": "models/Meta-Llama-3-8B-Instruct",
            "config_overrides": "rope_theta=16000000",
        },
        "datasets": ds_map,
        "training_defaults": {
            "per_device_train_batch_size": 1,
            "global_batch_size": 128,
            "learning_rate": 8e-6,
            "min_lr_ratio": 0.1,
            "warmup_ratio": 0.1,
            "bf16": True,
            "per_device_max_tokens": 131072,
            "seq_parallel_size": 8,
            "fsdp_strategy": 1,
            "gradient_checkpointing": True,
            "num_gpus": 8,
            "num_nodes": 1,
            "seed": 42,
            "wandb_project": "prolong_mix_search",
            "wandb_mode": "offline",
        },
        "strategy": {
            "type": strategy_type,
        },
        "stages": {
            "proxy": {
                "enabled": True,
                "max_steps": int(max_proxy_steps),
                "save_steps": int(max_proxy_steps),
                "metric": "avg_loss_last_n",
                "avg_last_n_steps": 50,
                "top_n": int(top_n),
            },
            "full": {
                "enabled": True,
                "max_steps": int(max_full_steps),
                "save_steps": 500,
            },
            "helmet": {
                "enabled": True,
                "tasks": ["recall", "rag", "rerank", "cite", "longqa", "summ", "icl"],
                "checkpoint": "final",
            },
        },
    }

    if strategy_type == "grid" and mixes:
        config["strategy"]["mixes"] = mixes
    elif strategy_type == "heuristic":
        if mixes:
            config["strategy"]["initial_mix"] = mixes[0]["ratios"]
        config["strategy"]["adjustment_step"] = 0.05
        config["strategy"]["max_iterations"] = 8

    # Write config
    config_path = os.path.join(PROJECT_ROOT, "configs", f"{exp_name}.yaml")
    os.makedirs(os.path.dirname(config_path), exist_ok=True)
    with open(config_path, "w") as f:
        yaml.dump(config, f, default_flow_style=False, allow_unicode=True, sort_keys=False)

    yaml_content = yaml.dump(config, default_flow_style=False, allow_unicode=True, sort_keys=False)

    msg = (
        f"Config saved to: `configs/{exp_name}.yaml`\n\n"
        f"To run:\n```bash\npython -m mix_harness.cli run --config configs/{exp_name}.yaml\n```"
    )
    return msg, yaml_content


# ===================================================================
# Build Gradio App
# ===================================================================

def create_app():
    with gr.Blocks(theme=THEME, title="ProLong Mix Harness Dashboard") as app:
        gr.Markdown("# ProLong Data Mix Experiment Dashboard")
        gr.Markdown("Manage and monitor data mixing ratio experiments for long-context LLM training.")

        # ---------------------------------------------------------------
        # Tab 1: Dashboard
        # ---------------------------------------------------------------
        with gr.Tab("Experiment Dashboard"):
            with gr.Row():
                refresh_btn = gr.Button("Refresh", variant="secondary", size="sm")

            progress_chart = gr.Plot(label="Experiment Progress")
            with gr.Row():
                summary_md = gr.Markdown()
            exp_table = gr.Dataframe(
                headers=["Name", "Stage", "Proxy", "Full", "HELMET", "Status"],
                label="All Experiments & Runs",
                interactive=False,
            )

            def refresh_dashboard():
                chart = get_experiment_progress_chart()
                md, rows = render_experiment_table()
                return chart, md, rows if rows else []

            refresh_btn.click(refresh_dashboard, outputs=[progress_chart, summary_md, exp_table])
            app.load(refresh_dashboard, outputs=[progress_chart, summary_md, exp_table])

        # ---------------------------------------------------------------
        # Tab 2: Mix Visualization
        # ---------------------------------------------------------------
        with gr.Tab("Mix Visualization"):
            with gr.Row():
                config_dropdown = gr.Dropdown(
                    choices=get_config_choices(),
                    label="Select Config",
                    interactive=True,
                )
                refresh_config_btn = gr.Button("Refresh", variant="secondary", size="sm")

            with gr.Row():
                pie_chart = gr.Plot(label="Mix Ratios (Pie)")
            mix_info_md = gr.Markdown()
            bar_chart = gr.Plot(label="Mix Comparison (Stacked Bar)")

            def update_mix_viz(config_name):
                if not config_name:
                    return go.Figure(), "", go.Figure()
                pie, info = render_mix_ratios(config_name)
                bar = render_mix_comparison_bar(config_name)
                return pie, info, bar

            config_dropdown.change(update_mix_viz, inputs=[config_dropdown],
                                   outputs=[pie_chart, mix_info_md, bar_chart])

            def refresh_configs():
                return gr.update(choices=get_config_choices())
            refresh_config_btn.click(refresh_configs, outputs=[config_dropdown])

        # ---------------------------------------------------------------
        # Tab 3: Training Monitor
        # ---------------------------------------------------------------
        with gr.Tab("Training Monitor"):
            with gr.Row():
                run_selector = gr.Dropdown(
                    choices=get_run_choices(),
                    label="Select Training Runs",
                    multiselect=True,
                    interactive=True,
                )
                refresh_runs_btn = gr.Button("Refresh", variant="secondary", size="sm")

            loss_chart = gr.Plot(label="Loss Curves")
            loss_stats = gr.Markdown()

            with gr.Row():
                throughput_chart = gr.Plot(label="Throughput")
                lr_chart = gr.Plot(label="Learning Rate")

            def update_training_monitor(selected):
                if not selected:
                    empty = go.Figure()
                    empty.update_layout(height=350)
                    return empty, "", empty, empty
                loss_fig, stats = render_loss_curve(selected)
                tp_fig = render_throughput_chart(selected)
                lr_fig = render_lr_chart(selected)
                return loss_fig, stats, tp_fig, lr_fig

            run_selector.change(update_training_monitor, inputs=[run_selector],
                                outputs=[loss_chart, loss_stats, throughput_chart, lr_chart])

            def refresh_runs():
                return gr.update(choices=get_run_choices())
            refresh_runs_btn.click(refresh_runs, outputs=[run_selector])

        # ---------------------------------------------------------------
        # Tab 4: Evaluation Results
        # ---------------------------------------------------------------
        with gr.Tab("Evaluation Results"):
            with gr.Row():
                eval_refresh_btn = gr.Button("Refresh", variant="secondary", size="sm")

            gr.Markdown("### HELMET Benchmark Results")
            helmet_radar = gr.Plot(label="HELMET Radar")
            helmet_rec_md = gr.Markdown()
            helmet_table = gr.Dataframe(
                headers=["Rank", "Experiment", "Mix", "Avg Score", "Task Scores"],
                label="HELMET Ranking",
                interactive=False,
            )

            gr.Markdown("---")
            gr.Markdown("### Proxy (Stage 1) Ranking")
            proxy_chart = gr.Plot(label="Proxy Ranking")
            proxy_summary = gr.Markdown()

            def refresh_eval():
                radar, rec, rows = render_helmet_results()
                proxy_fig, proxy_md = render_proxy_ranking()
                return radar, rec, rows if rows else [], proxy_fig, proxy_md

            eval_refresh_btn.click(refresh_eval,
                                    outputs=[helmet_radar, helmet_rec_md, helmet_table,
                                             proxy_chart, proxy_summary])
            app.load(refresh_eval,
                      outputs=[helmet_radar, helmet_rec_md, helmet_table,
                               proxy_chart, proxy_summary])

        # ---------------------------------------------------------------
        # Tab 5: Create Experiment
        # ---------------------------------------------------------------
        with gr.Tab("Create Experiment"):
            gr.Markdown("### Create a New Mix Experiment Config")

            with gr.Row():
                exp_name_input = gr.Textbox(label="Experiment Name", placeholder="e.g. my_grid_v1")
                strategy_dropdown = gr.Dropdown(
                    choices=["grid", "heuristic", "manual"],
                    label="Strategy",
                    value="grid",
                )

            # Dataset selection
            datasets = scan_mds_datasets()
            ds_names = [os.path.basename(ds["abs_path"]) for ds in datasets]
            ds_selector = gr.CheckboxGroup(
                choices=ds_names,
                label="Select Datasets",
                value=ds_names[:5] if len(ds_names) >= 5 else ds_names,
            )

            with gr.Row():
                proxy_steps = gr.Number(label="Proxy Steps", value=300)
                full_steps = gr.Number(label="Full Steps", value=5000)
                top_n_input = gr.Number(label="Top N", value=3)

            ratio_input = gr.Textbox(
                label="Mix Ratios (one block per mix, blank line between mixes)",
                lines=12,
                placeholder=(
                    "balanced:\n"
                    "  finepdfs_edu: 0.2\n"
                    "  ultrafineweb: 0.2\n"
                    "  paper_codes: 0.2\n"
                    "  nextlong: 0.2\n"
                    "  longmit: 0.2\n"
                    "\n"
                    "pdf_heavy:\n"
                    "  finepdfs_edu: 0.4\n"
                    "  ultrafineweb: 0.2\n"
                    "  paper_codes: 0.2\n"
                    "  nextlong: 0.1\n"
                    "  longmit: 0.1"
                ),
            )

            create_btn = gr.Button("Generate Config", variant="primary")
            create_result = gr.Markdown()
            yaml_output = gr.Code(label="Generated YAML", language="yaml")

            create_btn.click(
                create_experiment_from_ui,
                inputs=[exp_name_input, strategy_dropdown, ds_selector,
                        proxy_steps, full_steps, top_n_input, ratio_input],
                outputs=[create_result, yaml_output],
            )

    return app


# ===================================================================
# Main
# ===================================================================

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="ProLong Mix Harness Dashboard")
    parser.add_argument("--port", type=int, default=7860, help="Server port")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Server host")
    parser.add_argument("--share", action="store_true", help="Create public Gradio link")
    args = parser.parse_args()

    app = create_app()
    app.launch(server_name=args.host, server_port=args.port, share=args.share)
