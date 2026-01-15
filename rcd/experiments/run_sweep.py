"""Parameter sweep runner for systematic experiments."""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from datetime import datetime
from copy import deepcopy

import numpy as np
from tqdm import tqdm

from ..registry.schema import RCDConfig, ShellSabraParams
from ..registry.run_registry import RunRegistry
from ..solvers.shell_sabra import SabraShellSolver
from ..perturbations.protocols import apply_perturbation, get_injection_index
from ..metrics.recoverability import compute_divergence_L2, compute_recoverability_score, compute_return_time
from ..metrics.cascade import compute_cascade_metrics
from ..metrics.coherence import compute_coherence_metrics
from ..utils.logging import logger
from ..viz.fig_phase_map import plot_phase_map


def run_single_point(
    config: RCDConfig,
    nu: float,
    forcing_amplitude: float,
    seed: int,
) -> dict:
    """Run a single parameter point.

    Parameters
    ----------
    config : RCDConfig
        Base configuration
    nu : float
        Viscosity override
    forcing_amplitude : float
        Forcing amplitude override
    seed : int
        Random seed

    Returns
    -------
    dict
        Results for this parameter point
    """
    # Create modified params
    params_dict = config.model.params.copy()
    params_dict["nu"] = nu
    params_dict["forcing_amplitude"] = forcing_amplitude
    params = ShellSabraParams(**params_dict)

    solver = SabraShellSolver(params, seed=seed)
    u0 = solver.get_initial_condition()

    # Run baseline
    t, u_baseline = solver.integrate(
        u0,
        config.time.t0,
        config.time.t1,
        config.time.dt,
        config.time.save_stride,
    )

    # Perturb and run
    inject_idx = get_injection_index(t, config.perturbation.t_inject)

    if config.perturbation.enabled:
        u_at_inject = u_baseline[inject_idx].copy()
        u_perturbed = apply_perturbation(
            u_at_inject,
            config.perturbation,
            solver.rng,
        )

        _, u_pert_trajectory = solver.integrate(
            u_perturbed,
            t[inject_idx],
            config.time.t1,
            config.time.dt,
            config.time.save_stride,
        )

        u_pert = np.zeros_like(u_baseline)
        u_pert[: inject_idx + 1] = u_baseline[: inject_idx + 1]
        u_pert[inject_idx:] = u_pert_trajectory[: len(u_baseline) - inject_idx]
    else:
        u_pert = u_baseline.copy()

    # Compute metrics
    D_L2 = compute_divergence_L2(u_baseline, u_pert)
    recov = compute_recoverability_score(D_L2, inject_idx)
    return_time = compute_return_time(
        D_L2, t, inject_idx, config.metrics.tolerances.recovery
    )

    cascade = compute_cascade_metrics(
        u_baseline, solver.k_n, nu, params.lambda_
    )
    coherence = compute_coherence_metrics(u_baseline)

    return {
        "nu": nu,
        "forcing_amplitude": forcing_amplitude,
        "seed": seed,
        "R_min": recov["R_min"],
        "D_inject": recov["D_inject"],
        "growth_factor": recov["growth_factor"],
        "return_time": return_time,
        "mean_energy": cascade["mean_energy"],
        "mean_dissipation": cascade["mean_dissipation"],
        "mean_flux": cascade["mean_flux"],
        "mean_alignment": coherence["mean_alignment"],
        "mean_correlation": coherence["mean_correlation"],
    }


def run_sweep(config: RCDConfig) -> None:
    """Run parameter sweep.

    Parameters
    ----------
    config : RCDConfig
        Configuration with sweep enabled
    """
    if not config.sweep.enabled:
        logger.error("Sweep not enabled in config")
        return

    grid = config.sweep.grid
    repeats = config.sweep.repeats

    # Get parameter lists
    nu_vals = grid.nu or [config.model.params.get("nu", 1e-7)]
    forcing_vals = grid.forcing_amplitude or [
        config.model.params.get("forcing_amplitude", 1.0)
    ]

    # Generate all combinations
    total_runs = len(nu_vals) * len(forcing_vals) * repeats
    logger.info(
        f"Starting sweep: {len(nu_vals)} nu values x {len(forcing_vals)} forcing values x {repeats} repeats = {total_runs} runs"
    )

    results = []
    base_seed = config.run.seed

    for i, (nu, f_amp) in enumerate(
        tqdm(
            list(itertools.product(nu_vals, forcing_vals)),
            desc="Sweep grid",
        )
    ):
        for rep in range(repeats):
            seed = base_seed + i * repeats + rep
            try:
                result = run_single_point(config, nu, f_amp, seed)
                results.append(result)
            except Exception as e:
                logger.warn(f"Failed at nu={nu}, f_amp={f_amp}, seed={seed}: {e}")
                results.append({
                    "nu": nu,
                    "forcing_amplitude": f_amp,
                    "seed": seed,
                    "error": str(e),
                })

    # Create output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    sweep_dir = Path(config.run.out_dir) / "runs" / f"sweep_{timestamp}"
    sweep_dir.mkdir(parents=True, exist_ok=True)

    # Save as CSV
    try:
        import pandas as pd
        df = pd.DataFrame(results)
        csv_path = sweep_dir / "sweep_table.csv"
        df.to_csv(csv_path, index=False)
        logger.info(f"Saved sweep table to {csv_path}")
    except ImportError:
        logger.warn("pandas not available, skipping CSV output")
        df = None

    # Save summary JSON
    summary = {
        "timestamp": timestamp,
        "config": config.model_dump(),
        "nu_values": nu_vals,
        "forcing_values": forcing_vals,
        "repeats": repeats,
        "total_runs": len(results),
        "successful_runs": len([r for r in results if "error" not in r]),
    }
    summary_path = sweep_dir / "sweep_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    # Generate phase map
    figures_dir = Path(config.run.out_dir) / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    plot_phase_map(df, summary, figures_dir / "phase_map.png")
    logger.info(f"Generated phase map at {figures_dir / 'phase_map.png'}")
