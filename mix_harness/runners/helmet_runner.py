"""HELMET benchmark evaluation runner."""

import json
import logging
import os
import subprocess
import time
from typing import Dict, List, Optional

from mix_harness.config import ExperimentConfig
from mix_harness.state import HelmetResult
from mix_harness.utils import ensure_dir

logger = logging.getLogger(__name__)


class HelmetRunner:
    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.helmet_dir = os.path.join(
            config.project_root, config.stages.helmet.helmet_dir
        )

    def _validate(self):
        """Check that HELMET is available."""
        if not os.path.isdir(self.helmet_dir):
            raise RuntimeError(
                f"HELMET directory not found: {self.helmet_dir}\n"
                f"Clone it first: git clone https://github.com/princeton-nlp/helmet.git {self.helmet_dir}"
            )
        eval_py = os.path.join(self.helmet_dir, "eval.py")
        if not os.path.isfile(eval_py):
            raise RuntimeError(f"HELMET eval.py not found: {eval_py}")

    def run(self, checkpoint_path: str, mix_name: str) -> HelmetResult:
        """Run HELMET evaluation on a checkpoint."""
        self._validate()
        stage = self.config.stages.helmet
        results_dir = os.path.join(
            self.config.experiment.output_dir, "helmet", mix_name
        )
        ensure_dir(results_dir)

        logger.info(f"=== HELMET evaluation: {mix_name} ===")
        logger.info(f"Checkpoint: {checkpoint_path}")
        logger.info(f"Tasks: {stage.tasks}")

        task_scores = {}

        for task in stage.tasks:
            config_path = os.path.join(self.helmet_dir, "configs", f"{task}.yaml")
            if not os.path.isfile(config_path):
                logger.warning(f"HELMET config not found: {config_path}, skipping task '{task}'")
                continue

            task_output_dir = os.path.join(results_dir, task)
            ensure_dir(task_output_dir)
            log_path = os.path.join(task_output_dir, "eval.log")

            logger.info(f"Running HELMET task: {task}")

            cmd = [
                "python", os.path.join(self.helmet_dir, "eval.py"),
                "--config", config_path,
                "--model_name_or_path", checkpoint_path,
                "--output_dir", results_dir,
                "--tag", mix_name,
                "--seed", str(stage.seed),
                "--use_chat_template", str(stage.chat_template).lower(),
            ]

            env = os.environ.copy()
            env["PYTHONPATH"] = self.config.project_root

            with open(log_path, "w") as log_f:
                process = subprocess.Popen(
                    cmd,
                    stdout=log_f,
                    stderr=subprocess.STDOUT,
                    env=env,
                    cwd=self.helmet_dir,
                )
                exit_code = process.wait()

            if exit_code != 0:
                logger.error(f"HELMET task '{task}' failed. Check {log_path}")
                task_scores[task] = 0.0
            else:
                score = self._parse_task_score(results_dir, task, mix_name)
                task_scores[task] = score
                logger.info(f"HELMET task '{task}' score: {score:.4f}")

        # Compute average
        valid_scores = [s for s in task_scores.values() if s > 0]
        avg_score = sum(valid_scores) / len(valid_scores) if valid_scores else 0.0

        result = HelmetResult(
            mix_name=mix_name,
            task_scores=task_scores,
            avg_score=avg_score,
            completed_at=time.strftime("%Y-%m-%d %H:%M:%S"),
            results_dir=results_dir,
        )

        logger.info(
            f"HELMET result for '{mix_name}': avg_score={avg_score:.4f}, "
            f"tasks={task_scores}"
        )

        return result

    def _parse_task_score(self, results_dir: str, task: str, tag: str) -> float:
        """Parse HELMET output to extract task score.

        HELMET writes results as JSON files in the output directory.
        The exact format depends on HELMET version, so we try several patterns.
        """
        # Pattern 1: {output_dir}/{tag}_{task}.json
        for pattern_fn in [
            lambda: os.path.join(results_dir, f"{tag}_{task}.json"),
            lambda: os.path.join(results_dir, f"{task}.json"),
            lambda: os.path.join(results_dir, task, "results.json"),
        ]:
            path = pattern_fn()
            if os.path.isfile(path):
                try:
                    with open(path, "r") as f:
                        data = json.load(f)
                    # Try common score keys
                    for key in ["score", "accuracy", "f1", "exact_match", "rouge_l",
                                "avg_score", "overall"]:
                        if key in data:
                            return float(data[key])
                    # If data is a dict with task-level results, try averaging
                    if isinstance(data, dict):
                        scores = [v for v in data.values() if isinstance(v, (int, float))]
                        if scores:
                            return sum(scores) / len(scores)
                except (json.JSONDecodeError, ValueError) as e:
                    logger.warning(f"Error parsing {path}: {e}")

        logger.warning(f"Could not find score for task '{task}' in {results_dir}")
        return 0.0
