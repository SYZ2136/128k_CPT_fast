"""Data backend for the Gradio dashboard.

Reads experiment_state.json, trainer_state.json, and dataset metadata
to provide data to the frontend components.
"""

import json
import glob
import os
import math
from typing import Dict, List, Optional, Tuple

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ---------------------------------------------------------------------------
# Dataset metadata
# ---------------------------------------------------------------------------

def scan_mds_datasets(datasets_dir: str = None) -> List[dict]:
    """Scan the datasets/ directory and return metadata for each MDS dataset."""
    if datasets_dir is None:
        datasets_dir = os.path.join(PROJECT_ROOT, "datasets")

    results = []
    for index_path in sorted(glob.glob(os.path.join(datasets_dir, "**", "index.json"), recursive=True)):
        ds_dir = os.path.dirname(index_path)
        rel_path = os.path.relpath(ds_dir, PROJECT_ROOT)
        try:
            with open(index_path) as f:
                index = json.load(f)
            n_shards = len(index.get("shards", []))
            # Sum shard sizes
            total_samples = sum(s.get("samples", 0) for s in index.get("shards", []))
            # Size on disk
            size_bytes = sum(
                os.path.getsize(os.path.join(ds_dir, s.get("raw_data", {}).get("basename", "")))
                for s in index.get("shards", [])
                if os.path.exists(os.path.join(ds_dir, s.get("raw_data", {}).get("basename", "")))
            )
            columns = [c["name"] for c in index.get("column_encodings", index.get("columns", {}).keys() if isinstance(index.get("columns"), dict) else [])]
        except Exception:
            n_shards = 0
            total_samples = 0
            size_bytes = 0
            columns = []

        results.append({
            "path": rel_path,
            "abs_path": ds_dir,
            "n_shards": n_shards,
            "total_samples": total_samples,
            "size_gb": round(size_bytes / (1024**3), 2),
            "columns": columns,
        })
    return results


# ---------------------------------------------------------------------------
# Experiment state
# ---------------------------------------------------------------------------

def list_experiments(experiments_dir: str = None) -> List[dict]:
    """List all experiments that have experiment_state.json."""
    if experiments_dir is None:
        experiments_dir = os.path.join(PROJECT_ROOT, "experiments")
    results = []
    if not os.path.isdir(experiments_dir):
        return results
    for name in sorted(os.listdir(experiments_dir)):
        state_path = os.path.join(experiments_dir, name, "experiment_state.json")
        if os.path.isfile(state_path):
            try:
                with open(state_path) as f:
                    state = json.load(f)
                results.append({
                    "name": name,
                    "state_path": state_path,
                    "current_stage": state.get("current_stage", "unknown"),
                    "proxy_done": len(state.get("proxy_results", {})),
                    "full_done": len(state.get("full_results", {})),
                    "helmet_done": len(state.get("helmet_results", {})),
                    "state": state,
                })
            except Exception:
                continue
    return results


def load_experiment_state(state_path: str) -> dict:
    """Load a full experiment state."""
    with open(state_path) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Training logs (from checkpoints/ or experiments/)
# ---------------------------------------------------------------------------

def list_training_runs(checkpoints_dir: str = None) -> List[dict]:
    """List all training runs that have trainer_state.json."""
    if checkpoints_dir is None:
        checkpoints_dir = os.path.join(PROJECT_ROOT, "checkpoints")
    results = []
    if not os.path.isdir(checkpoints_dir):
        return results

    for run_name in sorted(os.listdir(checkpoints_dir)):
        run_dir = os.path.join(checkpoints_dir, run_name)
        if not os.path.isdir(run_dir):
            continue
        # Find latest checkpoint
        checkpoints = []
        for entry in os.listdir(run_dir):
            if entry.startswith("checkpoint-"):
                try:
                    step = int(entry.split("-")[1])
                    checkpoints.append((step, os.path.join(run_dir, entry)))
                except (ValueError, IndexError):
                    continue
        if not checkpoints:
            continue
        checkpoints.sort()
        latest_step, latest_dir = checkpoints[-1]
        results.append({
            "name": run_name,
            "run_dir": run_dir,
            "latest_checkpoint": latest_dir,
            "latest_step": latest_step,
            "num_checkpoints": len(checkpoints),
        })
    return results


def load_training_log(checkpoint_dir: str) -> List[dict]:
    """Load log_history from a trainer_state.json."""
    state_path = os.path.join(checkpoint_dir, "trainer_state.json")
    if not os.path.isfile(state_path):
        return []
    with open(state_path) as f:
        state = json.load(f)
    return state.get("log_history", [])


def load_all_checkpoints_log(run_dir: str) -> List[dict]:
    """Load log_history from the latest checkpoint in a run directory."""
    checkpoints = []
    for entry in os.listdir(run_dir):
        if entry.startswith("checkpoint-"):
            try:
                step = int(entry.split("-")[1])
                checkpoints.append((step, os.path.join(run_dir, entry)))
            except (ValueError, IndexError):
                continue
    if not checkpoints:
        return []
    checkpoints.sort()
    # Use the latest checkpoint which has the most complete log
    _, latest_dir = checkpoints[-1]
    return load_training_log(latest_dir)


# ---------------------------------------------------------------------------
# Config files
# ---------------------------------------------------------------------------

def list_configs(configs_dir: str = None) -> List[dict]:
    """List available YAML config files."""
    if configs_dir is None:
        configs_dir = os.path.join(PROJECT_ROOT, "configs")
    results = []
    if not os.path.isdir(configs_dir):
        return results
    for fname in sorted(os.listdir(configs_dir)):
        if fname.endswith((".yaml", ".yml")):
            fpath = os.path.join(configs_dir, fname)
            results.append({"name": fname, "path": fpath})
    return results


def load_config_yaml(path: str) -> dict:
    """Load a YAML config file."""
    try:
        import yaml
    except ImportError:
        return {"error": "PyYAML not installed"}
    with open(path) as f:
        return yaml.safe_load(f)
