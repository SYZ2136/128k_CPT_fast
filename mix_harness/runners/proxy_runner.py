"""Stage 1: Proxy runner for short training to screen candidate mixes."""

import logging
import os
import time

from mix_harness.config import ExperimentConfig, MixDef
from mix_harness.runners.torchrun_launcher import TorchrunLauncher
from mix_harness.runners.metric_parser import (
    extract_metrics_from_run,
    find_final_checkpoint,
)
from mix_harness.state import ProxyResult
from mix_harness.utils import ensure_dir, format_mix_ratios

logger = logging.getLogger(__name__)


class ProxyRunner:
    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.launcher = TorchrunLauncher(config)

    def get_run_dir(self, mix: MixDef) -> str:
        return os.path.join(self.config.experiment.output_dir, "proxy", mix.name)

    def is_completed(self, mix: MixDef) -> bool:
        """Check if a proxy run already completed successfully."""
        run_dir = self.get_run_dir(mix)
        checkpoint = find_final_checkpoint(run_dir)
        if checkpoint is None:
            return False
        state_file = os.path.join(checkpoint, "trainer_state.json")
        return os.path.exists(state_file)

    def run(self, mix: MixDef) -> ProxyResult:
        """Run proxy training for a single mix and return results."""
        stage = self.config.stages.proxy
        run_dir = self.get_run_dir(mix)
        run_name = f"proxy_{self.config.experiment.name}_{mix.name}"

        logger.info(f"=== Proxy run: {mix.name} ===")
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
                logger.error(f"Proxy training failed for mix '{mix.name}'")
                return ProxyResult(
                    mix_name=mix.name,
                    final_loss=float("inf"),
                    avg_loss=float("inf"),
                    perplexity=float("inf"),
                    run_dir=run_dir,
                )
        else:
            logger.info(f"Proxy run already completed, extracting metrics")

        # Extract metrics
        metrics = extract_metrics_from_run(
            run_dir,
            metric_type=stage.metric,
            avg_last_n=stage.avg_last_n_steps,
        )

        result = ProxyResult(
            mix_name=mix.name,
            final_loss=metrics["final_loss"],
            avg_loss=metrics["avg_loss"],
            perplexity=metrics["perplexity"],
            completed_at=time.strftime("%Y-%m-%d %H:%M:%S"),
            run_dir=run_dir,
        )

        logger.info(
            f"Proxy result for '{mix.name}': "
            f"final_loss={metrics['final_loss']:.4f}, "
            f"avg_loss={metrics['avg_loss']:.4f}, "
            f"perplexity={metrics['perplexity']:.2f}"
        )

        return result
