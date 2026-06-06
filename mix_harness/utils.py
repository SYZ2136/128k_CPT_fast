"""Shared utility functions."""

import logging
import os
import socket
import time


def setup_logging(level: str = "INFO"):
    logging.basicConfig(
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        level=getattr(logging, level.upper(), logging.INFO),
    )


def find_free_port(start: int = 49152, end: int = 65535) -> int:
    """Find a free TCP port on localhost."""
    for port in range(start, end):
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.bind(("", port))
            s.close()
            return port
        except OSError:
            continue
    raise RuntimeError(f"No free port found in range {start}-{end}")


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def format_duration(seconds: float) -> str:
    """Format seconds into human-readable duration."""
    if seconds < 60:
        return f"{seconds:.0f}s"
    elif seconds < 3600:
        return f"{seconds / 60:.1f}m"
    else:
        h = int(seconds // 3600)
        m = int((seconds % 3600) // 60)
        return f"{h}h{m}m"


def normalize_proportions(ratios: dict) -> dict:
    """Normalize proportions to sum to 1.0."""
    total = sum(ratios.values())
    if total == 0:
        raise ValueError("Proportions sum to 0")
    return {k: v / total for k, v in ratios.items()}


def format_mix_ratios(ratios: dict) -> str:
    """Format mix ratios for display."""
    parts = [f"{k}={v:.2f}" for k, v in sorted(ratios.items())]
    return ", ".join(parts)
