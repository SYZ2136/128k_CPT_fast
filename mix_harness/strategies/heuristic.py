"""Heuristic iterative strategy: adjust mix proportions based on proxy results."""

import logging
from typing import Dict, List, Optional

from mix_harness.config import ExperimentConfig, MixDef
from mix_harness.strategies.base import MixStrategy
from mix_harness.utils import normalize_proportions

logger = logging.getLogger(__name__)


class HeuristicIterativeStrategy(MixStrategy):
    """Iteratively adjusts data mix proportions based on proxy training results.

    Strategy:
    1. Start from initial_mix
    2. Run proxy training
    3. Create N+1 candidate mixes by perturbing one dataset at a time:
       - For each dataset, create a variant that increases its proportion
       - Compare these variants' proxy loss against the baseline
    4. Adjust proportions: increase weight of datasets whose increased proportion
       led to lower loss, decrease others
    5. Repeat for max_iterations
    """

    def __init__(self, config: ExperimentConfig):
        self.config = config
        strat = config.strategy
        self.initial_mix = strat.initial_mix or {}
        self.adjustment_step = strat.adjustment_step
        self.max_iterations = strat.max_iterations
        self.min_proportion = strat.min_proportion
        self.max_proportion = strat.max_proportion
        self.direction = strat.direction

        self._iteration = 0
        self._current_best_mix = dict(self.initial_mix)
        self._history: List[dict] = []

    def generate_mixes(self, previous_results: Optional[Dict] = None) -> List[MixDef]:
        """Generate candidate mixes for the current iteration."""
        if self._iteration >= self.max_iterations:
            return []

        if self._iteration == 0:
            # First iteration: run the initial mix as baseline
            self._iteration += 1
            mix = MixDef(name="iter0_baseline", ratios=dict(self._current_best_mix))
            logger.info(f"Heuristic iteration 0: baseline mix {mix.ratios}")
            return [mix]

        # Process previous results to adjust
        if previous_results:
            self._process_results(previous_results)

        # Generate perturbation candidates
        candidates = self._generate_perturbations()
        self._iteration += 1
        return candidates

    def _process_results(self, results: Dict[str, float]):
        """Analyze previous results and update the best mix."""
        self._history.append(results)

        if len(self._history) < 2:
            return

        # Compare current candidates against baseline
        prev = self._history[-2]
        curr = self._history[-1]

        # Find the best performing mix from current round
        best_name = None
        best_metric = float("inf") if self.direction == "minimize" else float("-inf")

        for name, metric in curr.items():
            if self.direction == "minimize" and metric < best_metric:
                best_metric = metric
                best_name = name
            elif self.direction == "maximize" and metric > best_metric:
                best_metric = metric
                best_name = name

        if best_name:
            logger.info(f"Best mix from iteration: {best_name} (metric={best_metric:.4f})")

    def _generate_perturbations(self) -> List[MixDef]:
        """Generate perturbation candidates from the current best mix."""
        datasets = list(self._current_best_mix.keys())
        candidates = []

        # Candidate 1: current best as baseline
        baseline_name = f"iter{self._iteration}_baseline"
        candidates.append(MixDef(name=baseline_name, ratios=dict(self._current_best_mix)))

        # For each dataset, create a variant with increased proportion
        for ds in datasets:
            ratios = dict(self._current_best_mix)
            old_val = ratios[ds]

            # Increase this dataset's proportion
            new_val = min(old_val + self.adjustment_step, self.max_proportion)
            if new_val == old_val:
                continue

            ratios[ds] = new_val

            # Decrease others proportionally
            decrease_total = new_val - old_val
            other_datasets = [d for d in datasets if d != ds]
            other_total = sum(ratios[d] for d in other_datasets)

            if other_total > 0:
                for d in other_datasets:
                    share = ratios[d] / other_total
                    ratios[d] = max(ratios[d] - decrease_total * share, self.min_proportion)

            # Normalize to sum to 1.0
            ratios = normalize_proportions(ratios)

            name = f"iter{self._iteration}_boost_{ds}"
            candidates.append(MixDef(name=name, ratios=ratios))
            logger.info(f"Perturbation candidate: {name}, {ds}: {old_val:.3f} -> {ratios[ds]:.3f}")

        return candidates

    def is_complete(self) -> bool:
        return self._iteration >= self.max_iterations

    def get_state(self) -> dict:
        return {
            "iteration": self._iteration,
            "current_best_mix": self._current_best_mix,
            "history": self._history,
        }

    def load_state(self, state: dict):
        self._iteration = state.get("iteration", 0)
        self._current_best_mix = state.get("current_best_mix", dict(self.initial_mix))
        self._history = state.get("history", [])
