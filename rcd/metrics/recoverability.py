"""Recoverability metrics for perturbation analysis.

This module implements the core recoverability diagnostics. See
:mod:`rcd.metrics.definitions` for formal mathematical definitions.

Key Metrics
-----------
- D_s(t) : Divergence between baseline and perturbed trajectories in H^s norm
- R_s   : Recoverability score = inf_{t >= t_inj} D_s(t) / D_s(t_inj)
- G     : Growth factor = sup_{t >= t_inj} D_s(t) / D_s(t_inj)
- tau_return : First time when D_s(t) <= alpha * D_s(t_inj)

Interpretation
--------------
- R_s < 1 : Perturbation partially recovered (dissipation dominates)
- R_s = 1 : Perturbation neither grew nor decayed (marginal)
- R_s > 1 : Perturbation amplified (may still be bounded)

These are OPERATIONAL diagnostics. R_s < 1 does not prove stability;
R_s > 1 does not prove blow-up. See the accompanying paper for details.
"""

from __future__ import annotations

import numpy as np

from ..registry.schema import MetricsConfig


def compute_divergence_L2(
    u_baseline: np.ndarray, u_pert: np.ndarray
) -> np.ndarray:
    """Compute L2 divergence D_0(t) = ||u(t) - u_epsilon(t)||_{L^2}.

    This corresponds to s=0 (L^2 norm) in the Sobolev divergence definition.

    Parameters
    ----------
    u_baseline : np.ndarray
        Baseline trajectory u(t), shape (nt, ...) where ... is spatial dims
    u_pert : np.ndarray
        Perturbed trajectory u_epsilon(t), same shape as u_baseline

    Returns
    -------
    np.ndarray
        Divergence D_0(t) at each saved time, shape (nt,)
    """
    diff = u_baseline - u_pert
    if np.iscomplexobj(diff):
        # For complex arrays (shell model)
        return np.sqrt(np.sum(np.abs(diff) ** 2, axis=tuple(range(1, diff.ndim))))
    else:
        # For real arrays
        return np.sqrt(np.sum(diff**2, axis=tuple(range(1, diff.ndim))))


def compute_divergence_H1(
    u_baseline: np.ndarray, u_pert: np.ndarray, dx: float
) -> np.ndarray:
    """Compute H1 (Sobolev) divergence for 1D fields.

    H1 norm = sqrt(L2^2 + ||grad||_L2^2)

    Parameters
    ----------
    u_baseline : np.ndarray
        Baseline trajectory, shape (nt, nx)
    u_pert : np.ndarray
        Perturbed trajectory, same shape
    dx : float
        Grid spacing

    Returns
    -------
    np.ndarray
        H1 divergence at each time
    """
    diff = u_baseline - u_pert
    L2_sq = np.sum(diff**2, axis=1)

    # Compute gradient using spectral method
    nx = diff.shape[1]
    k = np.fft.rfftfreq(nx, d=dx / (2 * np.pi))
    diff_hat = np.fft.rfft(diff, axis=1)
    grad_hat = 1j * k * diff_hat
    grad = np.fft.irfft(grad_hat, n=nx, axis=1)

    grad_L2_sq = np.sum(grad**2, axis=1)
    return np.sqrt(L2_sq + grad_L2_sq)


def compute_recoverability_score(
    D: np.ndarray, inject_idx: int
) -> dict:
    """Compute recoverability score R_s and growth factor G.

    Definitions (from rcd.metrics.definitions):
        R_s := inf_{t >= t_inj} D_s(t) / D_s(t_inj)
        G   := sup_{t >= t_inj} D_s(t) / D_s(t_inj)

    Interpretation:
        R_s < 1  : Perturbation partially recovered
        R_s = 1  : Marginal (no recovery, no growth)
        R_s > 1  : Perturbation amplified
        G > 1    : Transient or sustained amplification occurred

    Parameters
    ----------
    D : np.ndarray
        Divergence array D_s(t)
    inject_idx : int
        Index of perturbation injection t_inj

    Returns
    -------
    dict
        Contains R_min (R_s), D_inject, D_final, D_max, growth_factor (G)
    """
    D_inject = D[inject_idx]
    D_post_inject = D[inject_idx:]

    if D_inject < 1e-14:
        # No effective perturbation
        return {
            "R_min": 1.0,
            "D_inject": float(D_inject),
            "D_final": float(D[-1]),
            "D_max": float(np.max(D_post_inject)),
            "growth_factor": 1.0,
        }

    R_min = float(np.min(D_post_inject) / D_inject)
    D_max = float(np.max(D_post_inject))
    growth_factor = float(D_max / D_inject)

    return {
        "R_min": R_min,
        "D_inject": float(D_inject),
        "D_final": float(D[-1]),
        "D_max": D_max,
        "growth_factor": growth_factor,
    }


def compute_return_time(
    D: np.ndarray, t: np.ndarray, inject_idx: int, tol: float = 0.1
) -> float | None:
    """Compute return time tau_return.

    Definition (from rcd.metrics.definitions):
        tau_return := inf{ t > t_inj : D_s(t) <= alpha * D_s(t_inj) }

    where alpha is the recovery tolerance (default 0.1 = 90% recovery).

    Parameters
    ----------
    D : np.ndarray
        Divergence array D_s(t)
    t : np.ndarray
        Time array
    inject_idx : int
        Index of injection t_inj
    tol : float
        Recovery tolerance alpha (default 0.1)

    Returns
    -------
    float or None
        Return time tau_return, or None if D never drops below threshold
    """
    D_inject = D[inject_idx]
    if D_inject < 1e-14:
        return 0.0

    threshold = tol * D_inject
    for i in range(inject_idx + 1, len(D)):
        if D[i] <= threshold:
            return float(t[i] - t[inject_idx])
    return None


def compute_energy(u: np.ndarray) -> np.ndarray:
    """Compute kinetic energy E = 0.5 ||u||_2^2.

    Parameters
    ----------
    u : np.ndarray
        Field array, shape (nt, ...) or (...)

    Returns
    -------
    np.ndarray or float
        Energy at each time (or scalar if single snapshot)
    """
    if u.ndim == 1:
        if np.iscomplexobj(u):
            return 0.5 * np.sum(np.abs(u) ** 2)
        return 0.5 * np.sum(u**2)
    else:
        if np.iscomplexobj(u):
            return 0.5 * np.sum(np.abs(u) ** 2, axis=tuple(range(1, u.ndim)))
        return 0.5 * np.sum(u**2, axis=tuple(range(1, u.ndim)))


def compute_dissipation_1d(
    u: np.ndarray, nu: float, dx: float
) -> np.ndarray:
    """Compute dissipation rate nu * ||u_x||_2^2 for 1D field.

    Parameters
    ----------
    u : np.ndarray
        Field array, shape (nt, nx) or (nx,)
    nu : float
        Viscosity
    dx : float
        Grid spacing

    Returns
    -------
    np.ndarray or float
        Dissipation at each time
    """
    single = u.ndim == 1
    if single:
        u = u[np.newaxis, :]

    nx = u.shape[1]
    k = np.fft.rfftfreq(nx, d=dx / (2 * np.pi))
    u_hat = np.fft.rfft(u, axis=1)
    ux_hat = 1j * k * u_hat
    ux = np.fft.irfft(ux_hat, n=nx, axis=1)
    diss = nu * np.sum(ux**2, axis=1)

    if single:
        return diss[0]
    return diss


def compute_max_gradient_1d(u: np.ndarray, dx: float) -> np.ndarray:
    """Compute maximum gradient ||u_x||_inf for 1D field.

    Parameters
    ----------
    u : np.ndarray
        Field array, shape (nt, nx) or (nx,)
    dx : float
        Grid spacing

    Returns
    -------
    np.ndarray or float
        Max gradient at each time
    """
    single = u.ndim == 1
    if single:
        u = u[np.newaxis, :]

    nx = u.shape[1]
    k = np.fft.rfftfreq(nx, d=dx / (2 * np.pi))
    u_hat = np.fft.rfft(u, axis=1)
    ux_hat = 1j * k * u_hat
    ux = np.fft.irfft(ux_hat, n=nx, axis=1)
    max_grad = np.max(np.abs(ux), axis=1)

    if single:
        return max_grad[0]
    return max_grad


def compute_all_metrics(
    u_baseline: np.ndarray,
    u_pert: np.ndarray,
    t: np.ndarray,
    inject_idx: int,
    config: MetricsConfig,
    nu: float = None,
    dx: float = None,
) -> dict:
    """Compute all requested metrics.

    Parameters
    ----------
    u_baseline : np.ndarray
        Baseline trajectory
    u_pert : np.ndarray
        Perturbed trajectory
    t : np.ndarray
        Time array
    inject_idx : int
        Injection index
    config : MetricsConfig
        Metrics configuration
    nu : float, optional
        Viscosity for dissipation calculation
    dx : float, optional
        Grid spacing

    Returns
    -------
    dict
        All computed metrics
    """
    results = {}

    # Divergence curves
    if "L2" in config.norms:
        D_L2 = compute_divergence_L2(u_baseline, u_pert)
        results["D_L2"] = D_L2.tolist()

        if "recoverability" in config.compute:
            recov = compute_recoverability_score(D_L2, inject_idx)
            results.update(recov)

            return_time = compute_return_time(
                D_L2, t, inject_idx, config.tolerances.recovery
            )
            results["return_time"] = return_time

    if "H1" in config.norms and dx is not None and not np.iscomplexobj(u_baseline):
        D_H1 = compute_divergence_H1(u_baseline, u_pert, dx)
        results["D_H1"] = D_H1.tolist()

    # Energy and dissipation
    if "energy" in config.compute:
        E_baseline = compute_energy(u_baseline)
        E_pert = compute_energy(u_pert)
        results["energy_baseline"] = E_baseline.tolist() if hasattr(E_baseline, "tolist") else E_baseline
        results["energy_pert"] = E_pert.tolist() if hasattr(E_pert, "tolist") else E_pert

    if "dissipation" in config.compute and nu is not None and dx is not None:
        if not np.iscomplexobj(u_baseline):
            diss = compute_dissipation_1d(u_baseline, nu, dx)
            results["dissipation"] = diss.tolist() if hasattr(diss, "tolist") else diss

    if "max_gradient" in config.compute and dx is not None:
        if not np.iscomplexobj(u_baseline):
            max_grad = compute_max_gradient_1d(u_baseline, dx)
            results["max_gradient"] = max_grad.tolist() if hasattr(max_grad, "tolist") else max_grad

    return results
