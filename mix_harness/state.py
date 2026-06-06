"""Experiment state persistence for breakpoint resume."""

import json
import os
import hashlib
import time
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Any


@dataclass
class ProxyResult:
    mix_name: str
    final_loss: float
    avg_loss: float
    perplexity: float
    loss_curve: List[dict] = field(default_factory=list)
    completed_at: str = ""
    run_dir: str = ""


@dataclass
class FullResult:
    mix_name: str
    final_loss: float
    loss_curve: List[dict] = field(default_factory=list)
    checkpoint_path: str = ""
    completed_at: str = ""
    run_dir: str = ""


@dataclass
class HelmetResult:
    mix_name: str
    task_scores: Dict[str, float] = field(default_factory=dict)
    avg_score: float = 0.0
    completed_at: str = ""
    results_dir: str = ""


class ExperimentState:
    def __init__(self, state_path: str, config_hash: str = ""):
        self.state_path = state_path
        self.config_hash = config_hash
        self.proxy_results: Dict[str, ProxyResult] = {}
        self.full_results: Dict[str, FullResult] = {}
        self.helmet_results: Dict[str, HelmetResult] = {}
        self.strategy_state: Dict[str, Any] = {}
        self.current_phase: str = "init"

    def is_proxy_done(self, mix_name: str) -> bool:
        return mix_name in self.proxy_results

    def is_full_done(self, mix_name: str) -> bool:
        return mix_name in self.full_results

    def is_helmet_done(self, mix_name: str) -> bool:
        return mix_name in self.helmet_results

    def record_proxy_result(self, result: ProxyResult):
        self.proxy_results[result.mix_name] = result

    def record_full_result(self, result: FullResult):
        self.full_results[result.mix_name] = result

    def record_helmet_result(self, result: HelmetResult):
        self.helmet_results[result.mix_name] = result

    def get_top_proxy_mixes(self, top_n: int) -> List[str]:
        """Return top_n mix names sorted by lowest proxy loss."""
        if not self.proxy_results:
            return []
        sorted_results = sorted(
            self.proxy_results.values(),
            key=lambda r: r.avg_loss,
        )
        return [r.mix_name for r in sorted_results[:top_n]]

    def get_checkpoint_path(self, mix_name: str) -> Optional[str]:
        if mix_name in self.full_results:
            return self.full_results[mix_name].checkpoint_path
        return None

    def save(self):
        """Atomically save state to JSON."""
        os.makedirs(os.path.dirname(self.state_path), exist_ok=True)
        data = {
            "config_hash": self.config_hash,
            "current_phase": self.current_phase,
            "strategy_state": self.strategy_state,
            "proxy_results": {k: asdict(v) for k, v in self.proxy_results.items()},
            "full_results": {k: asdict(v) for k, v in self.full_results.items()},
            "helmet_results": {k: asdict(v) for k, v in self.helmet_results.items()},
            "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        tmp_path = self.state_path + ".tmp"
        with open(tmp_path, "w") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        os.replace(tmp_path, self.state_path)

    @classmethod
    def load_or_create(cls, state_path: str, config_hash: str = "") -> "ExperimentState":
        if os.path.exists(state_path):
            return cls._load(state_path, config_hash)
        return cls(state_path=state_path, config_hash=config_hash)

    @classmethod
    def _load(cls, state_path: str, config_hash: str) -> "ExperimentState":
        with open(state_path, "r") as f:
            data = json.load(f)

        state = cls(state_path=state_path, config_hash=config_hash)

        if data.get("config_hash") and config_hash and data["config_hash"] != config_hash:
            import logging
            logging.getLogger(__name__).warning(
                "Config hash mismatch. The config may have changed since the last run. "
                "Continuing with existing state, but results may be inconsistent."
            )

        state.current_phase = data.get("current_phase", "init")
        state.strategy_state = data.get("strategy_state", {})

        for k, v in data.get("proxy_results", {}).items():
            state.proxy_results[k] = ProxyResult(**v)

        for k, v in data.get("full_results", {}).items():
            state.full_results[k] = FullResult(**v)

        for k, v in data.get("helmet_results", {}).items():
            state.helmet_results[k] = HelmetResult(**v)

        return state


def hash_config(config_path: str) -> str:
    """Compute a hash of the config file for change detection."""
    with open(config_path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:16]
