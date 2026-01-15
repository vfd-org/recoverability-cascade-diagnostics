"""Recoverability curves visualization.

Generates figures showing:
- Normalized divergence D_s(t) / D_s(t_inject)
- Recoverability score R_s = inf_{t >= t_inj} D_s(t) / D_s(t_inj)
- Growth factor G = sup_{t >= t_inj} D_s(t) / D_s(t_inj)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


def plot_recoverability_curves(
    arrays: dict[str, np.ndarray],
    results: dict[str, Any],
    output_path: Path | str,
) -> None:
    """Generate recoverability curves figure.

    Parameters
    ----------
    arrays : dict
        Contains 't', 'u' or 'u_baseline', 'u_pert' arrays
    results : dict
        Contains metrics like 'D_L2', 'inject_idx', etc.
    output_path : Path or str
        Where to save the figure
    """
    t = arrays.get("t", np.arange(len(arrays.get("u", arrays.get("u_baseline", [[]])))))

    # Get divergence data
    if "D_L2" in results:
        D_L2 = np.array(results["D_L2"])
    else:
        # Compute from arrays
        u_base = arrays.get("u_baseline", arrays.get("u"))
        u_pert = arrays.get("u_pert")
        if u_pert is None:
            D_L2 = np.zeros(len(t))
        else:
            diff = u_base - u_pert
            if np.iscomplexobj(diff):
                D_L2 = np.sqrt(np.sum(np.abs(diff) ** 2, axis=tuple(range(1, diff.ndim))))
            else:
                D_L2 = np.sqrt(np.sum(diff**2, axis=tuple(range(1, diff.ndim))))

    # Get injection index
    inject_idx = results.get("inject_idx", 0)
    inject_time = results.get("inject_time", t[inject_idx] if inject_idx < len(t) else 0)

    if inject_idx < len(D_L2) and D_L2[inject_idx] > 1e-14:
        D_normalized = D_L2 / D_L2[inject_idx]
    else:
        D_normalized = D_L2

    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)

    # Top: normalized divergence with formal notation
    ax1 = axes[0]
    ax1.semilogy(t, D_normalized, 'b-', linewidth=1.5, label=r'$D_s(t) / D_s(t_{\mathrm{inj}})$')
    ax1.axvline(t[inject_idx], color='red', linestyle='--', alpha=0.8, linewidth=1.5)
    ax1.axhline(1.0, color='gray', linestyle=':', alpha=0.6)

    # Annotate injection point
    ax1.annotate(
        rf'$t_{{\mathrm{{inj}}}} = {inject_time:.2f}$',
        xy=(t[inject_idx], 1.0),
        xytext=(t[inject_idx] + (t[-1] - t[0]) * 0.05, 1.5),
        fontsize=9,
        arrowprops=dict(arrowstyle='->', color='red', alpha=0.7),
        color='red',
    )

    ax1.set_ylabel(r'$D_s(t) / D_s(t_{\mathrm{inj}})$', fontsize=11)
    ax1.set_title('Recoverability Diagnostic: Normalized Divergence', fontsize=12)
    ax1.legend(loc='upper left', fontsize=9)
    ax1.grid(True, alpha=0.3)

    # Bottom: energy and dissipation if available
    ax2 = axes[1]
    has_energy = False

    if "energy_baseline" in results:
        E = np.array(results["energy_baseline"])
        ax2.plot(t[:len(E)], E, 'b-', linewidth=1.5, label=r'$E(t) = \frac{1}{2}\|u\|^2$')
        has_energy = True

    if "enstrophy" in results:
        ens = np.array(results["enstrophy"])
        if has_energy:
            ax2_twin = ax2.twinx()
            ax2_twin.plot(t[:len(ens)], ens, 'g--', linewidth=1.5, label=r'Enstrophy $\|\nabla u\|^2$')
            ax2_twin.set_ylabel(r'Enstrophy', fontsize=10, color='green')
            ax2_twin.tick_params(axis='y', labelcolor='green')
            ax2_twin.legend(loc='upper right', fontsize=9)
        else:
            ax2.plot(t[:len(ens)], ens, 'g-', linewidth=1.5, label='Enstrophy')
            has_energy = True

    if has_energy:
        ax2.axvline(t[inject_idx], color='red', linestyle='--', alpha=0.8, linewidth=1.5)
        ax2.set_xlabel('Time $t$', fontsize=11)
        ax2.set_ylabel(r'Energy $E(t)$', fontsize=10, color='blue')
        ax2.tick_params(axis='y', labelcolor='blue')
        ax2.legend(loc='upper left', fontsize=9)
        ax2.grid(True, alpha=0.3)
    else:
        # Just show raw divergence
        ax2.plot(t, D_L2, 'b-', linewidth=1.5, label=r'$D_s(t) = \|u(t) - u_\epsilon(t)\|$')
        ax2.axvline(t[inject_idx], color='red', linestyle='--', alpha=0.8, linewidth=1.5)
        ax2.set_xlabel('Time $t$', fontsize=11)
        ax2.set_ylabel(r'$D_s(t)$', fontsize=11)
        ax2.legend(fontsize=9)
        ax2.grid(True, alpha=0.3)

    # Add metrics summary box
    R_min = results.get("R_min", None)
    G = results.get("growth_factor", None)
    return_time = results.get("return_time", None)

    if R_min is not None:
        text_lines = [
            r'$R_s = %.4f$' % R_min,
        ]
        if G is not None:
            text_lines.append(r'$G = %.4f$' % G)
        if return_time is not None:
            text_lines.append(r'$\tau_{\mathrm{return}} = %.3f$' % return_time)
        else:
            text_lines.append(r'$\tau_{\mathrm{return}} = \infty$ (no recovery)')

        # Add interpretation
        if R_min < 1.0:
            text_lines.append('')
            text_lines.append(r'$R_s < 1$: partial recovery')
        elif R_min > 1.0:
            text_lines.append('')
            text_lines.append(r'$R_s > 1$: perturbation amplified')

        ax1.text(
            0.98, 0.98, '\n'.join(text_lines),
            transform=ax1.transAxes,
            verticalalignment='top',
            horizontalalignment='right',
            fontsize=9,
            fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.9, edgecolor='gray'),
        )

    # Add numerical status if instability occurred
    num_status = results.get("numerical_status", {})
    if not num_status.get("baseline_stable", True):
        term_time = num_status.get("baseline_termination_time", "?")
        ax1.text(
            0.02, 0.02,
            f'Integration terminated at t={term_time:.3f}\n(numerical instability)',
            transform=ax1.transAxes,
            verticalalignment='bottom',
            horizontalalignment='left',
            fontsize=8,
            color='red',
            bbox=dict(boxstyle='round', facecolor='mistyrose', alpha=0.9),
        )

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
