"""Grid search strategy: enumerate predefined mix configurations."""

import logging
from typing import Dict, List, Optional

from mix_harness.config import ExperimentConfig, MixDef
from mix_harness.strategies.base import MixStrategy

logger = logging.getLogger(__name__)


class GridSearchStrategy(MixStrategy):
    def __init__(self, config: ExperimentConfig):
        self.mixes = config.strategy.mixes
        self._generated = False

    def generate_mixes(self, previous_results: Optional[Dict] = None) -> List[MixDef]:
        """Return all predefined mixes at once."""
        if self._generated:
            return []
        self._generated = True
        logger.info(f"Grid search: generating {len(self.mixes)} candidate mixes")
        for mix in self.mixes:
            total = sum(mix.ratios.values())
            logger.info(f"  {mix.name}: {mix.ratios} (sum={total:.3f})")
        return self.mixes

    def is_complete(self) -> bool:
        return self._generated

    def get_state(self) -> dict:
        return {"generated": self._generated}

    def load_state(self, state: dict):
        self._generated = state.get("generated", False)
