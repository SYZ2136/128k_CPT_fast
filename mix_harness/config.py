"""YAML configuration loading, validation, and dataclass definitions."""

import os
import yaml
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any


@dataclass
class ExperimentInfo:
    name: str
    output_dir: str
    description: str = ""


@dataclass
class ModelConfig:
    model_name_or_path: str
    tokenizer_name: str
    config_overrides: str = ""
    config_overrides_json: str = ""


@dataclass
class TrainingDefaults:
    per_device_train_batch_size: int = 1
    global_batch_size: int = 128
    learning_rate: float = 8e-6
    min_lr_ratio: float = 0.1
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = 0.1
    bf16: bool = True
    per_device_max_tokens: int = 131072
    seq_parallel_size: int = 1
    fsdp_strategy: int = 1
    gradient_checkpointing: bool = True
    num_gpus: int = 8
    num_nodes: int = 1
    seed: int = 42
    wandb_project: str = "prolong_mix_search"
    wandb_mode: str = "offline"
    adam_beta1: float = 0.9
    adam_beta2: float = 0.95
    weight_decay: float = 0.1
    max_grad_norm: float = 1.0
    dataloader_num_workers: int = 1
    cuda_empty_cache: bool = True


@dataclass
class MixDef:
    name: str
    ratios: Dict[str, float]


@dataclass
class GridStrategyConfig:
    mixes: List[MixDef]


@dataclass
class HeuristicStrategyConfig:
    initial_mix: Dict[str, float]
    adjustment_step: float = 0.05
    max_iterations: int = 8
    metric: str = "final_loss"
    direction: str = "minimize"
    min_proportion: float = 0.02
    max_proportion: float = 0.8


@dataclass
class StrategyConfig:
    type: str  # "grid" | "heuristic" | "manual"
    # Grid / Manual fields
    mixes: List[MixDef] = field(default_factory=list)
    # Heuristic fields
    initial_mix: Optional[Dict[str, float]] = None
    adjustment_step: float = 0.05
    max_iterations: int = 8
    metric: str = "final_loss"
    direction: str = "minimize"
    min_proportion: float = 0.02
    max_proportion: float = 0.8


@dataclass
class ProxyStageConfig:
    enabled: bool = True
    max_steps: int = 300
    save_steps: int = 300
    logging_steps: int = 1
    metric: str = "avg_loss_last_n"
    avg_last_n_steps: int = 50
    top_n: int = 3
    overrides: Dict[str, Any] = field(default_factory=dict)


@dataclass
class FullStageConfig:
    enabled: bool = True
    max_steps: int = 5000
    save_steps: int = 500
    logging_steps: int = 1
    overrides: Dict[str, Any] = field(default_factory=dict)


@dataclass
class HelmetStageConfig:
    enabled: bool = True
    tasks: List[str] = field(default_factory=lambda: ["recall", "rag", "rerank", "cite", "longqa", "summ", "icl"])
    chat_template: bool = True
    seed: int = 42
    checkpoint: str = "final"
    helmet_dir: str = "helmet"


@dataclass
class StagesConfig:
    proxy: ProxyStageConfig = field(default_factory=ProxyStageConfig)
    full: FullStageConfig = field(default_factory=FullStageConfig)
    helmet: HelmetStageConfig = field(default_factory=HelmetStageConfig)


@dataclass
class ExperimentConfig:
    experiment: ExperimentInfo
    model: ModelConfig
    datasets: Dict[str, str]  # alias -> MDS path
    training_defaults: TrainingDefaults
    strategy: StrategyConfig
    stages: StagesConfig
    project_root: str = ""  # Set at load time


def _parse_mixes(mixes_raw: List[dict]) -> List[MixDef]:
    result = []
    for m in mixes_raw:
        result.append(MixDef(name=m["name"], ratios=m["ratios"]))
    return result


def _resolve_path(path: str, project_root: str) -> str:
    if os.path.isabs(path):
        return path
    return os.path.join(project_root, path)


def load_config(config_path: str, project_root: str = "") -> ExperimentConfig:
    """Load and validate experiment config from YAML file."""
    if not project_root:
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(config_path)))

    with open(config_path, "r") as f:
        raw = yaml.safe_load(f)

    # Experiment info
    exp_raw = raw["experiment"]
    experiment = ExperimentInfo(
        name=exp_raw["name"],
        output_dir=_resolve_path(exp_raw["output_dir"], project_root),
        description=exp_raw.get("description", ""),
    )

    # Model config
    model_raw = raw["model"]
    model = ModelConfig(
        model_name_or_path=_resolve_path(model_raw["model_name_or_path"], project_root),
        tokenizer_name=_resolve_path(model_raw.get("tokenizer_name", model_raw["model_name_or_path"]), project_root),
        config_overrides=model_raw.get("config_overrides", ""),
        config_overrides_json=model_raw.get("config_overrides_json", ""),
    )

    # Datasets: resolve relative paths
    datasets = {}
    for alias, path in raw["datasets"].items():
        datasets[alias] = _resolve_path(path, project_root)

    # Training defaults
    td_raw = raw.get("training_defaults", {})
    training_defaults = TrainingDefaults(**{k: v for k, v in td_raw.items() if hasattr(TrainingDefaults, k)})

    # Strategy
    strat_raw = raw["strategy"]
    strategy = StrategyConfig(
        type=strat_raw["type"],
        mixes=_parse_mixes(strat_raw.get("mixes", [])),
        initial_mix=strat_raw.get("initial_mix"),
        adjustment_step=strat_raw.get("adjustment_step", 0.05),
        max_iterations=strat_raw.get("max_iterations", 8),
        metric=strat_raw.get("metric", "final_loss"),
        direction=strat_raw.get("direction", "minimize"),
        min_proportion=strat_raw.get("min_proportion", 0.02),
        max_proportion=strat_raw.get("max_proportion", 0.8),
    )

    # Stages
    stages_raw = raw.get("stages", {})

    proxy_raw = stages_raw.get("proxy", {})
    proxy = ProxyStageConfig(**{k: v for k, v in proxy_raw.items() if hasattr(ProxyStageConfig, k)})

    full_raw = stages_raw.get("full", {})
    full = FullStageConfig(**{k: v for k, v in full_raw.items() if hasattr(FullStageConfig, k)})

    helmet_raw = stages_raw.get("helmet", {})
    helmet = HelmetStageConfig(**{k: v for k, v in helmet_raw.items() if hasattr(HelmetStageConfig, k)})

    stages = StagesConfig(proxy=proxy, full=full, helmet=helmet)

    config = ExperimentConfig(
        experiment=experiment,
        model=model,
        datasets=datasets,
        training_defaults=training_defaults,
        strategy=strategy,
        stages=stages,
        project_root=project_root,
    )

    validate_config(config)
    return config


def validate_config(config: ExperimentConfig):
    """Validate config consistency."""
    errors = []

    # Validate strategy type
    if config.strategy.type not in ("grid", "heuristic", "manual"):
        errors.append(f"Unknown strategy type: {config.strategy.type}")

    # Validate dataset aliases in mixes
    all_mixes = config.strategy.mixes
    if config.strategy.type == "heuristic" and config.strategy.initial_mix:
        all_mixes = [MixDef(name="initial", ratios=config.strategy.initial_mix)]

    for mix in all_mixes:
        for alias in mix.ratios:
            if alias not in config.datasets:
                errors.append(f"Mix '{mix.name}' references unknown dataset alias: '{alias}'")

        total = sum(mix.ratios.values())
        if abs(total - 1.0) > 0.01:
            errors.append(f"Mix '{mix.name}' proportions sum to {total:.4f}, expected 1.0")

    # Validate grid/manual have mixes defined
    if config.strategy.type in ("grid", "manual") and not config.strategy.mixes:
        errors.append(f"Strategy '{config.strategy.type}' requires 'mixes' to be defined")

    # Validate heuristic has initial_mix
    if config.strategy.type == "heuristic" and not config.strategy.initial_mix:
        errors.append("Heuristic strategy requires 'initial_mix' to be defined")

    # Validate dataset paths exist
    for alias, path in config.datasets.items():
        if not os.path.exists(path):
            errors.append(f"Dataset '{alias}' path does not exist: {path}")

    if errors:
        raise ValueError("Config validation errors:\n" + "\n".join(f"  - {e}" for e in errors))
