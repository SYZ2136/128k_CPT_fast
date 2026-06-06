"""Stage 2: Full training runner."""

import logging
import os
import time

from mix_harness.config import ExperimentConfig, MixDef
from mix_harness.runners.torchrun_launcher import TorchrunLauncher
from mix_harness.runners.metric_parser import (
    extract_metrics_from_run,
    find_final_checkpoint,
)
from mix_harness.state import FullResult
from mix_harness.utils import ensure_dir, format_mix_ratios

logger = logging.getLogger(__name__)


class FullRunner:
    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.launcher = TorchrunLauncher(config)

    def get_run_dir(self, mix: MixDef) -> str:
        return os.path.join(self.config.experiment.output_dir, "full", mix.name)

    def is_completed(self, mix: MixDef) -> bool:
        """Check if a full training run already completed successfully."""
        run_dir = self.get_run_dir(mix)
        checkpoint = find_final_checkpoint(run_dir)
        if checkpoint is None:
            return False
        state_file = os.path.join(checkpoint, "trainer_state.json")
        return os.path.exists(state_file)

    def run(self, mix: MixDef) -> FullResult:
        """Run full training for a single mix and return results."""
        stage = self.config.stages.full
        run_dir = self.get_run_dir(mix)
        run_name = f"full_{self.config.experiment.name}_{mix.name}"

        logger.info(f"=== Full training run: {mix.name} ===")
        logger.info(f"Ratios: {format_mix_ratios(mix.ratios)}")
        logger.info(f"Steps: {stage.max_steps}")

        if not self.is_completed(mix):
            exit_code = self.launcher.launch(
                mix_ratios=mix.ratios,
                run_name=run_name,
                output_dir=run_dir,
                max_steps=stage.max_steps,
                save_steps=stage.save_steps,
                logging_steps=stage.logging_steps,
                overrides=stage.overrides,
            )
            if exit_code != 0:
                logger.error(f"Full training failed for mix '{mix.name}'")
                return FullResult(
                    mix_name=mix.name,
                    final_loss=float("inf"),
                    run_dir=run_dir,
                )
        else:
            logger.info(f"Full training already completed, extracting metrics")

        # Extract metrics
        metrics = extract_metrics_from_run(run_dir)

        # Find the final checkpoint path
        checkpoint_path = find_final_checkpoint(run_dir) or run_dir

        result = FullResult(
            mix_name=mix.name,
            final_loss=metrics["final_loss"],
            checkpoint_path=checkpoint_path,
            completed_at=time.strftime("%Y-%m-%d %H:%M:%S"),
            run_dir=run_dir,
        )

        logger.info(
            f"Full training result for '{mix.name}': "
            f"final_loss={metrics['final_loss']:.4f}, "
            f"checkpoint={checkpoint_path}"
        )

        return result
