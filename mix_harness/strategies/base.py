"""Abstract base class for mixing strategies."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from mix_harness.config import MixDef


class MixStrategy(ABC):
    @abstractmethod
    def generate_mixes(self, previous_results: Optional[Dict] = None) -> List[MixDef]:
        """Return list of candidate mixes for the current iteration.

        Args:
            previous_results: Dict mapping mix_name -> proxy metric value
                from previous iterations (for iterative strategies).

        Returns:
            List of MixDef with name and ratio proportions.
        """
        pass

    @abstractmethod
    def is_complete(self) -> bool:
        """Whether this strategy has exhausted all iterations."""
        pass

    @abstractmethod
    def get_state(self) -> dict:
        """Return serializable state for persistence."""
        pass

    @abstractmethod
    def load_state(self, state: dict):
        """Restore from serialized state."""
        pass
