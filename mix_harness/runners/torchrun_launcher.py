"""Build and execute torchrun commands for training."""

import logging
import os
import subprocess
import time
from typing import Dict, List, Optional

from mix_harness.config import ExperimentConfig, TrainingDefaults
from mix_harness.utils import find_free_port, ensure_dir

logger = logging.getLogger(__name__)


class TorchrunLauncher:
    def __init__(self, config: ExperimentConfig):
        self.config = config

    def build_command(
        self,
        mix_ratios: Dict[str, float],
        run_name: str,
        output_dir: str,
        max_steps: int,
        save_steps: int,
        logging_steps: int = 1,
        overrides: Optional[Dict] = None,
    ) -> List[str]:
        """Build the torchrun command as a list of arguments."""
        td = self.config.training_defaults
        num_gpus = td.num_gpus
        num_nodes = td.num_nodes

        # Find free port for rendezvous
        master_port = find_free_port()

        # Gradient accumulation
        accu = td.global_batch_size // td.per_device_train_batch_size // num_gpus // num_nodes

        # torchrun header
        cmd = [
            "torchrun",
            "--rdzv-backend=c10d",
            f"--rdzv-endpoint=localhost:{master_port}",
            f"--nnodes={num_nodes}",
            f"--nproc-per-node={num_gpus}",
            "-m", "training.train_language_model",
        ]

        # Merge training defaults with any stage overrides
        lr = td.learning_rate
        warmup_ratio = td.warmup_ratio
        min_lr_ratio = td.min_lr_ratio
        if overrides:
            lr = overrides.get("learning_rate", lr)
            warmup_ratio = overrides.get("warmup_ratio", warmup_ratio)
            min_lr_ratio = overrides.get("min_lr_ratio", min_lr_ratio)

        # Training arguments
        args = [
            "--report_to", "wandb",
            "--do_train",
            "--model_name", self.config.model.model_name_or_path,
            "--tokenizer_name", self.config.model.tokenizer_name,
            "--run_name", run_name,
            "--output_dir", output_dir,
            "--gradient_accumulation_steps", str(accu),
            "--per_device_train_batch_size", str(td.per_device_train_batch_size),
            "--per_device_eval_batch_size", str(td.per_device_train_batch_size),
            "--bf16",
            "--learning_rate", str(lr),
            "--min_lr_ratio", str(min_lr_ratio),
            "--lr_scheduler_type", td.lr_scheduler_type,
            "--max_grad_norm", str(td.max_grad_norm),
            "--adam_beta1", str(td.adam_beta1),
            "--adam_beta2", str(td.adam_beta2),
            "--weight_decay", str(td.weight_decay),
            "--warmup_ratio", str(warmup_ratio),
            "--optim", "adamw_torch",
            "--logging_steps", str(logging_steps),
            "--log_level", "info",
            "--max_steps", str(max_steps),
            "--save_steps", str(save_steps),
            "--dataloader_num_workers", str(td.dataloader_num_workers),
            "--disable_tqdm", "true",
            "--use_fast_tokenizer", "false",
            "--remove_unused_columns", "false",
            "--ddp_find_unused_parameters", "false",
            "--per_device_max_tokens", str(td.per_device_max_tokens),
            "--seed", str(td.seed),
        ]

        # Config overrides (rope_theta etc.)
        if self.config.model.config_overrides:
            args += ["--config_overrides", self.config.model.config_overrides]
        if self.config.model.config_overrides_json:
            args += ["--config_overrides_json", self.config.model.config_overrides_json]

        # Sequence parallelism
        if td.seq_parallel_size > 1:
            args += ["--seq_parallel_size", str(td.seq_parallel_size)]

        # CUDA empty cache
        if td.cuda_empty_cache:
            args += ["--cuda_empty_cache"]

        # Gradient checkpointing
        if td.gradient_checkpointing:
            args += ["--gradient_checkpointing"]

        # FSDP
        if td.fsdp_strategy > 0:
            args += ["--fsdp", "auto_wrap"]

        # Dataset paths with proportions
        args += ["--tokenized_mds_train"]
        for alias, proportion in mix_ratios.items():
            mds_path = self.config.datasets[alias]
            args.append(f"{mds_path}@{proportion}")

        cmd += args
        return cmd

    def build_env(self, output_dir: str) -> dict:
        """Build environment variables for the training process."""
        td = self.config.training_defaults
        env = os.environ.copy()
        env["PYTHONPATH"] = self.config.project_root
        env["LOGIT_BLOCK_SIZE"] = "2048"
        env["OMP_NUM_THREADS"] = str(td.num_gpus)
        env["WANDB_PROJECT"] = td.wandb_project
        env["WANDB_DIR"] = output_dir
        env["WANDB_MODE"] = td.wandb_mode
        env["TOKENIZERS_PARALLELISM"] = "true"

        if td.fsdp_strategy > 0:
            env["FSDP_SHARDING_STRATEGY"] = str(td.fsdp_strategy)
            env["FSDP_STATE_DICT_TYPE"] = "FULL_STATE_DICT"

        return env

    def launch(
        self,
        mix_ratios: Dict[str, float],
        run_name: str,
        output_dir: str,
        max_steps: int,
        save_steps: int,
        logging_steps: int = 1,
        overrides: Optional[Dict] = None,
    ) -> int:
        """Launch training and wait for completion. Returns exit code."""
        ensure_dir(output_dir)

        cmd = self.build_command(
            mix_ratios=mix_ratios,
            run_name=run_name,
            output_dir=output_dir,
            max_steps=max_steps,
            save_steps=save_steps,
            logging_steps=logging_steps,
            overrides=overrides,
        )
        env = self.build_env(output_dir)

        log_path = os.path.join(output_dir, "log.out")
        cmd_str = " ".join(cmd)
        logger.info(f"Launching training: {run_name}")
        logger.info(f"Command: {cmd_str}")
        logger.info(f"Output dir: {output_dir}")
        logger.info(f"Log: {log_path}")

        start_time = time.time()

        with open(log_path, "a") as log_f:
            log_f.write(f"\n{'='*80}\n")
            log_f.write(f"Command: {cmd_str}\n")
            log_f.write(f"Started: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            log_f.write(f"{'='*80}\n\n")
            log_f.flush()

            process = subprocess.Popen(
                cmd,
                stdout=log_f,
                stderr=subprocess.STDOUT,
                env=env,
                cwd=self.config.project_root,
            )
            exit_code = process.wait()

            elapsed = time.time() - start_time
            log_f.write(f"\n{'='*80}\n")
            log_f.write(f"Finished: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            log_f.write(f"Exit code: {exit_code}\n")
            log_f.write(f"Duration: {elapsed:.0f}s ({elapsed/3600:.1f}h)\n")
            log_f.write(f"{'='*80}\n")

        if exit_code != 0:
            logger.error(f"Training failed with exit code {exit_code}. Check {log_path}")
        else:
            logger.info(f"Training completed in {elapsed:.0f}s ({elapsed/3600:.1f}h)")

        return exit_code
