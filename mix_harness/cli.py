"""CLI entry point for the mix harness.

Usage:
    python -m mix_harness.cli run --config configs/example_grid_search.yaml
    python -m mix_harness.cli status --config configs/example_grid_search.yaml
    python -m mix_harness.cli report --config configs/example_grid_search.yaml
"""

import argparse
import os
import sys

from mix_harness.utils import setup_logging


def cmd_run(args):
    """Run the full experiment pipeline."""
    from mix_harness.orchestrator import Orchestrator
    orchestrator = Orchestrator(args.config, project_root=args.project_root)
    orchestrator.run()


def cmd_status(args):
    """Print current experiment status."""
    from mix_harness.orchestrator import Orchestrator
    orchestrator = Orchestrator(args.config, project_root=args.project_root)
    orchestrator.print_status()


def cmd_report(args):
    """Generate report from existing results."""
    from mix_harness.config import load_config
    from mix_harness.state import ExperimentState, hash_config
    from mix_harness.report import generate_report

    config = load_config(args.config, project_root=args.project_root)
    state_path = os.path.join(config.experiment.output_dir, "experiment_state.json")
    if not os.path.exists(state_path):
        print(f"No experiment state found at {state_path}")
        print("Run the experiment first with: python -m mix_harness.cli run --config <config.yaml>")
        sys.exit(1)

    state = ExperimentState.load_or_create(state_path, hash_config(args.config))
    report_path = generate_report(config, state)
    print(f"Report generated: {report_path}")


def cmd_dry_run(args):
    """Validate config and print what would be executed."""
    from mix_harness.config import load_config
    from mix_harness.strategies import create_strategy

    config = load_config(args.config, project_root=args.project_root)
    strategy = create_strategy(config)

    print(f"Experiment: {config.experiment.name}")
    print(f"Strategy: {config.strategy.type}")
    print(f"Output dir: {config.experiment.output_dir}")
    print(f"Model: {config.model.model_name_or_path}")
    print(f"Datasets ({len(config.datasets)}):")
    for alias, path in config.datasets.items():
        exists = os.path.exists(path)
        status = "OK" if exists else "MISSING"
        print(f"  {alias}: {path} [{status}]")

    mixes = strategy.generate_mixes()
    print(f"\nCandidate mixes ({len(mixes)}):")
    for mix in mixes:
        total = sum(mix.ratios.values())
        print(f"  {mix.name}: {mix.ratios} (sum={total:.3f})")

    print(f"\nStages:")
    if config.stages.proxy.enabled:
        print(f"  Proxy: {config.stages.proxy.max_steps} steps, top_n={config.stages.proxy.top_n}")
    if config.stages.full.enabled:
        print(f"  Full: {config.stages.full.max_steps} steps")
    if config.stages.helmet.enabled:
        print(f"  HELMET: tasks={config.stages.helmet.tasks}")

    # Show torchrun command for the first mix
    if mixes:
        from mix_harness.runners.torchrun_launcher import TorchrunLauncher
        launcher = TorchrunLauncher(config)
        cmd = launcher.build_command(
            mix_ratios=mixes[0].ratios,
            run_name=f"proxy_{config.experiment.name}_{mixes[0].name}",
            output_dir=os.path.join(config.experiment.output_dir, "proxy", mixes[0].name),
            max_steps=config.stages.proxy.max_steps if config.stages.proxy.enabled else config.stages.full.max_steps,
            save_steps=config.stages.proxy.save_steps if config.stages.proxy.enabled else config.stages.full.save_steps,
        )
        print(f"\nExample torchrun command (first mix):")
        print(f"  {' '.join(cmd)}")

    print("\nConfig validation: PASSED")


def main():
    parser = argparse.ArgumentParser(
        prog="mix_harness",
        description="ProLong data mixing ratio experiment harness",
    )
    parser.add_argument(
        "--project-root",
        default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        help="Project root directory (default: auto-detected)",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    # run
    run_parser = subparsers.add_parser("run", help="Run the full experiment pipeline")
    run_parser.add_argument("--config", required=True, help="Path to YAML config file")

    # status
    status_parser = subparsers.add_parser("status", help="Show experiment status")
    status_parser.add_argument("--config", required=True, help="Path to YAML config file")

    # report
    report_parser = subparsers.add_parser("report", help="Generate report from results")
    report_parser.add_argument("--config", required=True, help="Path to YAML config file")

    # dry-run
    dry_parser = subparsers.add_parser("dry-run", help="Validate config and show plan")
    dry_parser.add_argument("--config", required=True, help="Path to YAML config file")

    args = parser.parse_args()
    setup_logging(args.log_level)

    commands = {
        "run": cmd_run,
        "status": cmd_status,
        "report": cmd_report,
        "dry-run": cmd_dry_run,
    }
    commands[args.command](args)


if __name__ == "__main__":
    main()
