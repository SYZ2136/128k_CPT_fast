"""Manual strategy: user-specified single or multiple mixes."""

import logging
from typing import Dict, List, Optional

from mix_harness.config import ExperimentConfig, MixDef
from mix_harness.strategies.base import MixStrategy

logger = logging.getLogger(__name__)


class ManualStrategy(MixStrategy):
    def __init__(self, config: ExperimentConfig):
        self.mixes = config.strategy.mixes
        self._generated = False

    def generate_mixes(self, previous_results: Optional[Dict] = None) -> List[MixDef]:
        """Return the manually specified mixes."""
        if self._generated:
            return []
        self._generated = True
        logger.info(f"Manual strategy: {len(self.mixes)} mix(es) specified")
        return self.mixes

    def is_complete(self) -> bool:
        return self._generated

    def get_state(self) -> dict:
        return {"generated": self._generated}

    def load_state(self, state: dict):
        self._generated = state.get("generated", False)
