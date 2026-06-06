"""Top-level orchestrator: manages the full experiment workflow."""

import logging
import os
import time

from mix_harness.config import ExperimentConfig, MixDef, load_config
from mix_harness.state import ExperimentState, hash_config
from mix_harness.strategies import create_strategy
from mix_harness.runners.proxy_runner import ProxyRunner
from mix_harness.runners.full_runner import FullRunner
from mix_harness.runners.helmet_runner import HelmetRunner
from mix_harness.runners.metric_parser import get_selected_metric
from mix_harness.report import generate_report
from mix_harness.utils import ensure_dir, format_mix_ratios

logger = logging.getLogger(__name__)


class Orchestrator:
    def __init__(self, config_path: str, project_root: str = ""):
        self.config_path = config_path
        self.config = load_config(config_path, project_root)
        self.strategy = create_strategy(self.config)
        self.state = ExperimentState.load_or_create(
            state_path=os.path.join(self.config.experiment.output_dir, "experiment_state.json"),
            config_hash=hash_config(config_path),
        )

        # Restore strategy state if resuming
        if self.state.strategy_state:
            self.strategy.load_state(self.state.strategy_state)

        self.proxy_runner = ProxyRunner(self.config)
        self.full_runner = FullRunner(self.config)
        self.helmet_runner = HelmetRunner(self.config)

    def run(self):
        """Execute the full experiment workflow."""
        ensure_dir(self.config.experiment.output_dir)
        start_time = time.time()

        logger.info(f"{'='*60}")
        logger.info(f"Experiment: {self.config.experiment.name}")
        logger.info(f"Strategy: {self.config.strategy.type}")
        logger.info(f"Output: {self.config.experiment.output_dir}")
        logger.info(f"Datasets: {list(self.config.datasets.keys())}")
        logger.info(f"{'='*60}")

        while not self.strategy.is_complete():
            # Collect previous proxy results for iterative strategies
            prev_results = {}
            for name, result in self.state.proxy_results.items():
                prev_results[name] = result.avg_loss

            # Generate candidate mixes
            mixes = self.strategy.generate_mixes(previous_results=prev_results)
            if not mixes:
                break

            logger.info(f"\n{'='*60}")
            logger.info(f"Processing {len(mixes)} candidate mix(es)")
            logger.info(f"{'='*60}")

            # Stage 1: Proxy training
            if self.config.stages.proxy.enabled:
                self.state.current_phase = "proxy"
                self._run_proxy_stage(mixes)

            # Determine which mixes advance to full training
            if self.config.stages.proxy.enabled:
                top_names = self.state.get_top_proxy_mixes(
                    self.config.stages.proxy.top_n
                )
                top_mixes = [m for m in mixes if m.name in top_names]
                # Also include any mixes from previous iterations that are in the top
                all_known_mixes = {m.name: m for m in mixes}
                for name in top_names:
                    if name not in all_known_mixes:
                        # This mix is from a previous iteration - reconstruct MixDef
                        # (only happens with heuristic strategy)
                        logger.info(f"Top mix '{name}' is from a previous iteration, skipping re-training")

                logger.info(f"\nTop {len(top_mixes)} mix(es) advancing to full training:")
                for m in top_mixes:
                    pr = self.state.proxy_results.get(m.name)
                    metric_str = f"avg_loss={pr.avg_loss:.4f}" if pr else "N/A"
                    logger.info(f"  {m.name}: {format_mix_ratios(m.ratios)} ({metric_str})")
            else:
                top_mixes = mixes

            # Stage 2: Full training
            if self.config.stages.full.enabled:
                self.state.current_phase = "full"
                self._run_full_stage(top_mixes)

            # Stage 3: HELMET evaluation
            if self.config.stages.helmet.enabled:
                self.state.current_phase = "helmet"
                self._run_helmet_stage(top_mixes)

            # Save strategy state
            self.state.strategy_state = self.strategy.get_state()
            self.state.save()

        # Generate final report
        self.state.current_phase = "done"
        self.state.save()

        elapsed = time.time() - start_time
        logger.info(f"\n{'='*60}")
        logger.info(f"Experiment completed in {elapsed:.0f}s ({elapsed/3600:.1f}h)")
        logger.info(f"{'='*60}")

        report = generate_report(self.config, self.state)
        logger.info(f"\nReport saved to: {report}")

    def _run_proxy_stage(self, mixes: list):
        """Run proxy training for all candidate mixes."""
        logger.info(f"\n--- Stage 1: Proxy Training ({len(mixes)} mixes) ---")
        for i, mix in enumerate(mixes):
            if self.state.is_proxy_done(mix.name):
                logger.info(f"[{i+1}/{len(mixes)}] Skipping '{mix.name}' (already done)")
                continue
            logger.info(f"[{i+1}/{len(mixes)}] Running proxy for '{mix.name}'")
            result = self.proxy_runner.run(mix)
            self.state.record_proxy_result(result)
            self.state.save()

    def _run_full_stage(self, mixes: list):
        """Run full training for selected mixes."""
        logger.info(f"\n--- Stage 2: Full Training ({len(mixes)} mixes) ---")
        for i, mix in enumerate(mixes):
            if self.state.is_full_done(mix.name):
                logger.info(f"[{i+1}/{len(mixes)}] Skipping '{mix.name}' (already done)")
                continue
            logger.info(f"[{i+1}/{len(mixes)}] Running full training for '{mix.name}'")
            result = self.full_runner.run(mix)
            self.state.record_full_result(result)
            self.state.save()

    def _run_helmet_stage(self, mixes: list):
        """Run HELMET evaluation for fully trained mixes."""
        logger.info(f"\n--- Stage 3: HELMET Evaluation ({len(mixes)} mixes) ---")
        for i, mix in enumerate(mixes):
            if self.state.is_helmet_done(mix.name):
                logger.info(f"[{i+1}/{len(mixes)}] Skipping '{mix.name}' (already done)")
                continue
            if not self.state.is_full_done(mix.name):
                logger.warning(f"[{i+1}/{len(mixes)}] Skipping HELMET for '{mix.name}' (full training not done)")
                continue
            checkpoint = self.state.get_checkpoint_path(mix.name)
            if not checkpoint:
                logger.warning(f"No checkpoint found for '{mix.name}'")
                continue
            logger.info(f"[{i+1}/{len(mixes)}] Running HELMET for '{mix.name}'")
            result = self.helmet_runner.run(checkpoint, mix.name)
            self.state.record_helmet_result(result)
            self.state.save()

    def print_status(self):
        """Print current experiment status."""
        print(f"\nExperiment: {self.config.experiment.name}")
        print(f"Phase: {self.state.current_phase}")
        print(f"Output: {self.config.experiment.output_dir}")

        if self.state.proxy_results:
            print(f"\n--- Proxy Results ({len(self.state.proxy_results)}) ---")
            sorted_results = sorted(
                self.state.proxy_results.values(),
                key=lambda r: r.avg_loss,
            )
            for r in sorted_results:
                print(f"  {r.mix_name}: avg_loss={r.avg_loss:.4f}, final_loss={r.final_loss:.4f}")

        if self.state.full_results:
            print(f"\n--- Full Training Results ({len(self.state.full_results)}) ---")
            for name, r in self.state.full_results.items():
                print(f"  {name}: final_loss={r.final_loss:.4f}")

        if self.state.helmet_results:
            print(f"\n--- HELMET Results ({len(self.state.helmet_results)}) ---")
            for name, r in self.state.helmet_results.items():
                print(f"  {name}: avg_score={r.avg_score:.4f}")
                for task, score in r.task_scores.items():
                    print(f"    {task}: {score:.4f}")
