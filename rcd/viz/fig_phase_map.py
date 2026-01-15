"""Phase map visualization for parameter sweeps."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


def plot_phase_map(
    sweep_df: Any,  # pandas DataFrame or None
    sweep_summary: dict | None,
    output_path: Path | str,
) -> None:
    """Generate phase map figure from sweep results.

    2D heatmap with x=forcing amplitude, y=viscosity (or Re surrogate),
    color=recoverability score.

    Parameters
    ----------
    sweep_df : DataFrame or None
        Sweep results table
    sweep_summary : dict or None
        Summary of sweep
    output_path : Path or str
        Where to save the figure
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    if sweep_df is not None:
        try:
            import pandas as pd

            # Extract unique parameter values
            nu_vals = sorted(sweep_df["nu"].unique())
            forcing_vals = sorted(sweep_df["forcing_amplitude"].unique())

            # Create meshgrid for heatmap
            R_min_grid = np.zeros((len(nu_vals), len(forcing_vals)))
            return_time_grid = np.full((len(nu_vals), len(forcing_vals)), np.nan)

            for i, nu in enumerate(nu_vals):
                for j, f_amp in enumerate(forcing_vals):
                    mask = (sweep_df["nu"] == nu) & (sweep_df["forcing_amplitude"] == f_amp)
                    subset = sweep_df[mask]
                    if len(subset) > 0:
                        R_min_grid[i, j] = subset["R_min"].mean()
                        rt = subset["return_time"].dropna()
                        if len(rt) > 0:
                            return_time_grid[i, j] = rt.mean()

            # Left: R_min heatmap
            ax1 = axes[0]
            im1 = ax1.imshow(
                R_min_grid,
                aspect="auto",
                origin="lower",
                extent=[
                    forcing_vals[0], forcing_vals[-1],
                    nu_vals[0], nu_vals[-1],
                ],
            )
            plt.colorbar(im1, ax=ax1, label="R_min")

            # Add contour for transition
            if len(nu_vals) > 2 and len(forcing_vals) > 2:
                try:
                    F, N = np.meshgrid(forcing_vals, nu_vals)
                    cs = ax1.contour(
                        F, N, R_min_grid,
                        levels=[0.5, 1.0, 2.0],
                        colors=["white"],
                        linestyles=["--", "-", "--"],
                        linewidths=1.5,
                    )
                    ax1.clabel(cs, inline=True, fontsize=8)
                except Exception:
                    pass

            ax1.set_xlabel("Forcing Amplitude")
            ax1.set_ylabel(r"$\nu$ (viscosity)")
            ax1.set_title("Recoverability Score R_min")

            # Right: Return time heatmap
            ax2 = axes[1]
            im2 = ax2.imshow(
                return_time_grid,
                aspect="auto",
                origin="lower",
                extent=[
                    forcing_vals[0], forcing_vals[-1],
                    nu_vals[0], nu_vals[-1],
                ],
            )
            plt.colorbar(im2, ax=ax2, label="Return Time")
            ax2.set_xlabel("Forcing Amplitude")
            ax2.set_ylabel(r"$\nu$ (viscosity)")
            ax2.set_title("Return Time (NaN = no recovery)")

        except Exception as e:
            # Fallback if pandas fails
            axes[0].text(0.5, 0.5, f"Error: {e}", ha="center", va="center",
                         transform=axes[0].transAxes)
            axes[1].text(0.5, 0.5, "No data", ha="center", va="center",
                         transform=axes[1].transAxes)

    elif sweep_summary is not None:
        # Plot from summary dict
        ax1 = axes[0]
        ax1.text(
            0.5, 0.5,
            "Sweep summary available\n(DataFrame preferred for full plot)",
            ha="center", va="center",
            transform=ax1.transAxes,
        )

        ax2 = axes[1]
        # Show any available summary stats
        text = "\n".join(f"{k}: {v}" for k, v in list(sweep_summary.items())[:10])
        ax2.text(0.1, 0.9, text, ha="left", va="top", transform=ax2.transAxes,
                 fontsize=9, family="monospace")
        ax2.axis("off")

    else:
        for ax in axes:
            ax.text(0.5, 0.5, "No sweep data", ha="center", va="center",
                    transform=ax.transAxes)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)
