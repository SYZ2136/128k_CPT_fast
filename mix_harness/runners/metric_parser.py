"""Parse training metrics from trainer_state.json and log files."""

import json
import math
import os
import re
import logging
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


def find_final_checkpoint(output_dir: str) -> Optional[str]:
    """Find the checkpoint directory with the highest step number."""
    if not os.path.isdir(output_dir):
        return None
    checkpoints = []
    for entry in os.listdir(output_dir):
        if entry.startswith("checkpoint-"):
            try:
                step = int(entry.split("-")[1])
                checkpoints.append((step, os.path.join(output_dir, entry)))
            except (ValueError, IndexError):
                continue
    if not checkpoints:
        return None
    checkpoints.sort(key=lambda x: x[0])
    return checkpoints[-1][1]


def parse_trainer_state(checkpoint_dir: str) -> Optional[List[dict]]:
    """Load trainer_state.json and return log_history entries."""
    state_path = os.path.join(checkpoint_dir, "trainer_state.json")
    if not os.path.exists(state_path):
        logger.warning(f"trainer_state.json not found: {state_path}")
        return None

    with open(state_path, "r") as f:
        state = json.load(f)

    return state.get("log_history", [])


def extract_loss_entries(log_history: List[dict]) -> List[dict]:
    """Filter log entries that contain loss values (training steps only)."""
    return [entry for entry in log_history if "loss" in entry and "step" in entry]


def compute_proxy_metrics(
    log_history: List[dict],
    metric_type: str = "avg_loss_last_n",
    avg_last_n: int = 50,
) -> Dict[str, float]:
    """Extract proxy metrics from training log history.

    Returns dict with keys: final_loss, avg_loss, perplexity, loss_slope
    """
    loss_entries = extract_loss_entries(log_history)
    if not loss_entries:
        logger.warning("No loss entries found in log history")
        return {"final_loss": float("inf"), "avg_loss": float("inf"),
                "perplexity": float("inf"), "loss_slope": 0.0}

    # Final loss
    final_loss = loss_entries[-1]["loss"]

    # Average loss over last N steps
    last_n = loss_entries[-avg_last_n:]
    avg_loss = sum(e["loss"] for e in last_n) / len(last_n)

    # Perplexity
    perplexity = math.exp(min(final_loss, 20))  # Cap to avoid overflow

    # Loss slope (linear regression over last N steps)
    if len(last_n) >= 2:
        steps = [e["step"] for e in last_n]
        losses = [e["loss"] for e in last_n]
        n = len(steps)
        mean_x = sum(steps) / n
        mean_y = sum(losses) / n
        numer = sum((x - mean_x) * (y - mean_y) for x, y in zip(steps, losses))
        denom = sum((x - mean_x) ** 2 for x in steps)
        loss_slope = numer / denom if denom > 0 else 0.0
    else:
        loss_slope = 0.0

    return {
        "final_loss": final_loss,
        "avg_loss": avg_loss,
        "perplexity": perplexity,
        "loss_slope": loss_slope,
    }


def get_selected_metric(metrics: Dict[str, float], metric_type: str) -> float:
    """Get the value of the selected proxy metric."""
    mapping = {
        "final_loss": "final_loss",
        "avg_loss_last_n": "avg_loss",
        "loss_slope": "loss_slope",
    }
    key = mapping.get(metric_type, "avg_loss")
    return metrics.get(key, float("inf"))


def parse_log_file_losses(log_path: str) -> List[dict]:
    """Fallback: parse loss from log.out file using regex.

    Looks for lines like: {'loss': 1.9458, 'grad_norm': ..., 'step': 100}
    """
    if not os.path.exists(log_path):
        return []

    entries = []
    # Match the Python dict format in log output
    pattern = re.compile(r"'loss':\s*([\d.]+).*?'step':\s*(\d+)")

    with open(log_path, "r") as f:
        for line in f:
            m = pattern.search(line)
            if m:
                entries.append({
                    "loss": float(m.group(1)),
                    "step": int(m.group(2)),
                })
    return entries


def extract_metrics_from_run(output_dir: str, metric_type: str = "avg_loss_last_n",
                              avg_last_n: int = 50) -> Dict[str, float]:
    """Extract metrics from a completed training run.

    Tries trainer_state.json first, falls back to log.out parsing.
    """
    checkpoint_dir = find_final_checkpoint(output_dir)

    log_history = None
    if checkpoint_dir:
        log_history = parse_trainer_state(checkpoint_dir)

    if log_history:
        return compute_proxy_metrics(log_history, metric_type, avg_last_n)

    # Fallback: parse log file
    log_path = os.path.join(output_dir, "log.out")
    entries = parse_log_file_losses(log_path)
    if entries:
        logger.info(f"Using log file fallback, found {len(entries)} loss entries")
        return compute_proxy_metrics(entries, metric_type, avg_last_n)

    logger.error(f"No metrics found in {output_dir}")
    return {"final_loss": float("inf"), "avg_loss": float("inf"),
            "perplexity": float("inf"), "loss_slope": 0.0}
