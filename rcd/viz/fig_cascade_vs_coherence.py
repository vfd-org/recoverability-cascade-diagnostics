"""Cascade vs coherence visualization for shell models.

Diagnostic for cascade-coherence dynamics:
- Energy flux Π(t) ~ sum_n |Im(u_{n+1} * conj(u_n) * conj(u_{n-1})) * k_n|
- Phase coherence C(t) = sum_n w_n * cos(φ_n - φ_{n+1})
- Cascade-coherence gap: when dΠ/dt > 0 AND dC/dt < 0 simultaneously
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


def plot_cascade_vs_coherence(
    arrays: dict[str, np.ndarray],
    results: dict[str, Any],
    output_path: Path | str,
) -> None:
    """Generate cascade vs coherence figure.

    Shows regime where flux rises while coherence collapses—the
    "cascade outruns coherence" diagnostic signature.

    Parameters
    ----------
    arrays : dict
        Contains 't', 'u_shells' or 'u_shells_baseline' arrays
    results : dict
        Contains cascade and coherence metrics
    output_path : Path or str
        Where to save the figure
    """
    t = arrays.get("t", np.arange(100))

    # Extract metrics
    flux = results.get("flux", None)
    alignment = results.get("phase_alignment", None)
    correlation = results.get("complex_correlation", None)
    energy = results.get("total_energy", None)

    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    fig.suptitle('Cascade-Coherence Diagnostics (Shell Model)', fontsize=13, y=0.98)

    # Top left: Energy flux over time (summed across shells)
    ax1 = axes[0, 0]
    if flux is not None:
        flux = np.array(flux)
        if flux.ndim == 2:
            total_flux = np.sum(np.abs(flux), axis=1)
        else:
            total_flux = np.abs(flux)
        ax1.plot(t[:len(total_flux)], total_flux, 'b-', linewidth=1.5)
    ax1.set_xlabel('Time $t$', fontsize=10)
    ax1.set_ylabel(r'$\Pi_{\mathrm{total}}(t) = \sum_n |\Pi_n|$', fontsize=10)
    ax1.set_title('Energy Flux (Cascade Proxy)', fontsize=11)
    ax1.grid(True, alpha=0.3)

    # Top right: Phase alignment over time
    ax2 = axes[0, 1]
    if alignment is not None:
        alignment = np.array(alignment)
        ax2.plot(t[:len(alignment)], alignment, 'g-', linewidth=1.5)
    ax2.set_xlabel('Time $t$', fontsize=10)
    ax2.set_ylabel(r'$C(t) = \sum_n w_n \cos(\phi_n - \phi_{n+1})$', fontsize=10)
    ax2.set_title('Phase Coherence (Alignment Proxy)', fontsize=11)
    ax2.axhline(0, color='gray', linestyle=':', alpha=0.6, label='Incoherent')
    ax2.axhline(1, color='gray', linestyle='--', alpha=0.4, label='Fully aligned')
    ax2.legend(fontsize=8, loc='upper right')
    ax2.grid(True, alpha=0.3)

    # Bottom left: Flux vs Coherence scatter (trajectory in phase space)
    ax3 = axes[1, 0]
    if flux is not None and alignment is not None:
        flux_arr = np.array(flux)
        align_arr = np.array(alignment)
        if flux_arr.ndim == 2:
            flux_arr = np.sum(np.abs(flux_arr), axis=1)
        min_len = min(len(flux_arr), len(align_arr))

        scatter = ax3.scatter(
            flux_arr[:min_len],
            align_arr[:min_len],
            c=t[:min_len],
            cmap='plasma',
            alpha=0.7,
            s=15,
            edgecolors='none',
        )
        cbar = plt.colorbar(scatter, ax=ax3)
        cbar.set_label('Time $t$', fontsize=9)

        # Add arrow showing trajectory direction
        if min_len > 10:
            mid = min_len // 2
            ax3.annotate(
                '',
                xy=(flux_arr[mid+5], align_arr[mid+5]),
                xytext=(flux_arr[mid], align_arr[mid]),
                arrowprops=dict(arrowstyle='->', color='black', lw=1.5),
            )

    ax3.set_xlabel(r'$\Pi_{\mathrm{total}}$ (Flux)', fontsize=10)
    ax3.set_ylabel(r'$C$ (Coherence)', fontsize=10)
    ax3.set_title('Flux-Coherence Phase Space', fontsize=11)
    ax3.grid(True, alpha=0.3)

    # Add annotation for cascade-coherence gap
    ax3.text(
        0.02, 0.02,
        r'$\uparrow\Pi$ with $\downarrow C$:' + '\ncascade outruns coherence',
        transform=ax3.transAxes,
        fontsize=8,
        verticalalignment='bottom',
        bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.9),
    )

    # Bottom right: Energy spectrum
    ax4 = axes[1, 1]
    spectrum = results.get("energy_spectrum", None)
    if spectrum is not None:
        spectrum = np.array(spectrum)
        shells = np.arange(len(spectrum))
        ax4.semilogy(shells, spectrum, 'ko-', markersize=5, linewidth=1.5, label=r'$E_n = |u_n|^2$')

        # Add -5/3 reference line (Kolmogorov inertial range)
        if len(spectrum) > 5:
            # Find inertial range start (after forcing)
            start_n = 3
            k_ref = np.arange(start_n, len(spectrum) - 1)
            ref_amplitude = spectrum[start_n] * 1.5  # Offset for visibility
            ref_line = ref_amplitude * (2.0 ** (-(5/3) * (k_ref - start_n)))
            ax4.semilogy(k_ref, ref_line, 'r--', alpha=0.6, linewidth=1.5,
                        label=r'$k_n^{-5/3}$ (Kolmogorov)')
            ax4.legend(fontsize=9, loc='upper right')

    ax4.set_xlabel('Shell index $n$', fontsize=10)
    ax4.set_ylabel(r'$E_n = |u_n|^2$', fontsize=10)
    ax4.set_title('Energy Spectrum', fontsize=11)
    ax4.grid(True, alpha=0.3)

    # Add summary stats at bottom
    mean_flux = results.get("mean_flux", None)
    mean_align = results.get("mean_alignment", None)
    num_status = results.get("numerical_status", {})

    text_parts = []
    if mean_flux is not None:
        text_parts.append(r'$\langle|\Pi|\rangle = %.4e$' % mean_flux)
    if mean_align is not None:
        text_parts.append(r'$\langle C \rangle = %.4f$' % mean_align)

    if not num_status.get("baseline_stable", True):
        term_time = num_status.get("baseline_termination_time", "?")
        text_parts.append(f'Instability at t={term_time:.2f}')

    if text_parts:
        fig.text(
            0.5, 0.01,
            '  |  '.join(text_parts),
            ha='center',
            fontsize=10,
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.9, edgecolor='gray'),
        )

    plt.tight_layout(rect=[0, 0.04, 1, 0.96])
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
