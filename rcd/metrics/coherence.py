"""Coherence metrics for shell model analysis."""

import numpy as np


def compute_phase_alignment(u_shells: np.ndarray) -> np.ndarray:
    """Compute phase alignment between neighboring shells.

    Measures cos(phi_n - phi_{n+1}) weighted by energy.

    Parameters
    ----------
    u_shells : np.ndarray
        Complex shell velocities, shape (nt, N) or (N,)

    Returns
    -------
    np.ndarray
        Phase alignment at each time (scalar per time step)
    """
    single = u_shells.ndim == 1
    if single:
        u_shells = u_shells[np.newaxis, :]

    N = u_shells.shape[1]

    # Compute phase differences
    phases = np.angle(u_shells)
    phase_diff = phases[:, 1:] - phases[:, :-1]

    # Energy weights (geometric mean of neighbors)
    E = np.abs(u_shells) ** 2
    weights = np.sqrt(E[:, 1:] * E[:, :-1])
    weights = weights / (np.sum(weights, axis=1, keepdims=True) + 1e-14)

    # Weighted mean of cos(phase_diff)
    alignment = np.sum(weights * np.cos(phase_diff), axis=1)

    if single:
        return alignment[0]
    return alignment


def compute_complex_correlation(u_shells: np.ndarray) -> np.ndarray:
    """Compute complex correlation between neighboring shells.

    C_n = u_n * conj(u_{n+1})

    Parameters
    ----------
    u_shells : np.ndarray
        Complex shell velocities, shape (nt, N) or (N,)

    Returns
    -------
    np.ndarray
        Mean magnitude of correlation at each time
    """
    single = u_shells.ndim == 1
    if single:
        u_shells = u_shells[np.newaxis, :]

    # u_n * conj(u_{n+1})
    corr = u_shells[:, :-1] * np.conj(u_shells[:, 1:])
    mean_corr = np.mean(np.abs(corr), axis=1)

    if single:
        return mean_corr[0]
    return mean_corr


def compute_coherence_budget(u_shells: np.ndarray) -> dict:
    """Compute coherence budget proxy.

    A simple interpretable measure: how aligned are phases
    across the cascade compared to random phases.

    Parameters
    ----------
    u_shells : np.ndarray
        Complex shell velocities, shape (nt, N)

    Returns
    -------
    dict
        Coherence measures
    """
    if u_shells.ndim == 1:
        u_shells = u_shells[np.newaxis, :]

    N = u_shells.shape[1]

    # Phase alignment
    alignment = compute_phase_alignment(u_shells)

    # Complex correlation
    corr = compute_complex_correlation(u_shells)

    # Triadic phase coherence: phi_n - phi_{n-1} - phi_{n-2}
    # In a coherent cascade, this should be ~ constant
    phases = np.angle(u_shells)
    triadic = np.zeros(u_shells.shape[0])
    if N >= 3:
        triadic_phases = phases[:, 2:] - phases[:, 1:-1] - phases[:, :-2]
        # Measure spread of triadic phases
        triadic = np.std(np.cos(triadic_phases), axis=1)

    return {
        "phase_alignment": alignment.tolist() if hasattr(alignment, "tolist") else float(alignment),
        "complex_correlation": corr.tolist() if hasattr(corr, "tolist") else float(corr),
        "triadic_coherence_std": triadic.tolist() if hasattr(triadic, "tolist") else float(triadic),
        "mean_alignment": float(np.mean(alignment)),
        "mean_correlation": float(np.mean(corr)),
    }


def compute_coherence_metrics(u_shells: np.ndarray) -> dict:
    """Compute all coherence metrics.

    Parameters
    ----------
    u_shells : np.ndarray
        Shell velocities, shape (nt, N)

    Returns
    -------
    dict
        All coherence metrics
    """
    return compute_coherence_budget(u_shells)
