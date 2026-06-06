from mix_harness.strategies.base import MixStrategy
from mix_harness.strategies.grid import GridSearchStrategy
from mix_harness.strategies.heuristic import HeuristicIterativeStrategy
from mix_harness.strategies.manual import ManualStrategy

STRATEGY_REGISTRY = {
    "grid": GridSearchStrategy,
    "heuristic": HeuristicIterativeStrategy,
    "manual": ManualStrategy,
}


def create_strategy(config) -> MixStrategy:
    strategy_type = config.strategy.type
    if strategy_type not in STRATEGY_REGISTRY:
        raise ValueError(f"Unknown strategy type: {strategy_type}. Available: {list(STRATEGY_REGISTRY.keys())}")
    return STRATEGY_REGISTRY[strategy_type](config)
