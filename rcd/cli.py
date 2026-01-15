"""Command-line interface for RCD."""

import argparse
import sys
from pathlib import Path


def cmd_demo(args: argparse.Namespace) -> int:
    """Run a demo configuration."""
    from .registry.run_registry import load_config, RunRegistry
    from .utils.logging import logger

    config_path = Path(args.config)
    if not config_path.exists():
        logger.error(f"Config file not found: {config_path}")
        return 1

    logger.info(f"Loading config from {config_path}")
    config = load_config(config_path)

    registry = RunRegistry(config)
    run_dir = registry.setup()
    logger.info(f"Run directory: {run_dir}")

    # Import and run the appropriate solver
    if config.model.type == "burgers1d":
        from .solvers.burgers1d import run_burgers1d
        results = run_burgers1d(config, registry)
    elif config.model.type == "shell_sabra":
        from .solvers.shell_sabra import run_shell_sabra
        results = run_shell_sabra(config, registry)
    elif config.model.type == "ns2d":
        from .solvers.ns2d_vorticity import run_ns2d
        results = run_ns2d(config, registry)
    else:
        logger.error(f"Unknown model type: {config.model.type}")
        return 1

    registry.save_results(results)
    logger.info(f"Results saved to {run_dir}")
    return 0


def cmd_sweep(args: argparse.Namespace) -> int:
    """Run a parameter sweep."""
    from .registry.run_registry import load_config
    from .experiments.run_sweep import run_sweep
    from .utils.logging import logger

    config_path = Path(args.config)
    if not config_path.exists():
        logger.error(f"Config file not found: {config_path}")
        return 1

    logger.info(f"Loading config from {config_path}")
    config = load_config(config_path)

    if not config.sweep.enabled:
        logger.error("Sweep not enabled in config")
        return 1

    run_sweep(config)
    return 0


def cmd_figures(args: argparse.Namespace) -> int:
    """Generate figures from a run folder."""
    from .utils.logging import logger
    from .utils.io import load_arrays, load_json
    from .viz.fig_recoverability_curves import plot_recoverability_curves
    from .viz.fig_cascade_vs_coherence import plot_cascade_vs_coherence
    from .viz.fig_phase_map import plot_phase_map

    # Find run directory
    if args.run_dir:
        run_dir = Path(args.run_dir)
    else:
        # Find latest run
        runs_dir = Path("artifacts/runs")
        if not runs_dir.exists():
            logger.error("No runs directory found")
            return 1
        runs = sorted(runs_dir.iterdir(), key=lambda p: p.name, reverse=True)
        if not runs:
            logger.error("No runs found")
            return 1
        run_dir = runs[0]

    logger.info(f"Generating figures from {run_dir}")

    # Load data and generate figures
    arrays_path = run_dir / "arrays.npz"
    results_path = run_dir / "results.json"
    figures_dir = Path("artifacts/figures")
    figures_dir.mkdir(parents=True, exist_ok=True)

    if arrays_path.exists():
        arrays = load_arrays(arrays_path)
        results = load_json(results_path) if results_path.exists() else {}

        # Determine which figure to generate based on available data
        if "u" in arrays or "u_baseline" in arrays:
            plot_recoverability_curves(
                arrays, results, figures_dir / "recoverability_curves.png"
            )
            logger.info("Generated recoverability_curves.png")

        if "u_shells" in arrays or "u_shells_baseline" in arrays:
            plot_cascade_vs_coherence(
                arrays, results, figures_dir / "cascade_vs_coherence.png"
            )
            logger.info("Generated cascade_vs_coherence.png")

    # Check for sweep results
    sweep_path = run_dir / "sweep_table.csv"
    if sweep_path.exists() or (run_dir / "sweep_summary.json").exists():
        import pandas as pd
        if sweep_path.exists():
            sweep_df = pd.read_csv(sweep_path)
        else:
            sweep_df = None
        sweep_summary = (
            load_json(run_dir / "sweep_summary.json")
            if (run_dir / "sweep_summary.json").exists()
            else None
        )
        if sweep_df is not None or sweep_summary is not None:
            plot_phase_map(
                sweep_df, sweep_summary, figures_dir / "phase_map.png"
            )
            logger.info("Generated phase_map.png")

    return 0


def main() -> int:
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        prog="rcd",
        description="Recoverability Cascade Diagnostics - diagnostic toolkit",
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Demo command
    demo_parser = subparsers.add_parser("demo", help="Run a demo configuration")
    demo_parser.add_argument(
        "--config", "-c",
        required=True,
        help="Path to config YAML file",
    )

    # Sweep command
    sweep_parser = subparsers.add_parser("sweep", help="Run parameter sweep")
    sweep_parser.add_argument(
        "--config", "-c",
        required=True,
        help="Path to config YAML file",
    )

    # Figures command
    figures_parser = subparsers.add_parser(
        "figures", help="Generate figures from a run"
    )
    figures_parser.add_argument(
        "--run-dir", "-r",
        help="Run directory (default: latest)",
    )

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        return 1

    if args.command == "demo":
        return cmd_demo(args)
    elif args.command == "sweep":
        return cmd_sweep(args)
    elif args.command == "figures":
        return cmd_figures(args)

    return 1


if __name__ == "__main__":
    sys.exit(main())
