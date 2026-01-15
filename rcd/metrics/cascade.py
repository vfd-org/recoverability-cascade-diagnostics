"""Cascade metrics for shell model analysis."""

import numpy as np


def compute_shell_energy(u_shells: np.ndarray) -> np.ndarray:
    """Compute energy per shell E_n = |u_n|^2 / 2.

    Parameters
    ----------
    u_shells : np.ndarray
        Complex shell velocities, shape (nt, N) or (N,)

    Returns
    -------
    np.ndarray
        Energy per shell, same shape as input
    """
    return 0.5 * np.abs(u_shells) ** 2


def compute_total_energy(u_shells: np.ndarray) -> np.ndarray:
    """Compute total energy E = sum_n E_n.

    Parameters
    ----------
    u_shells : np.ndarray
        Complex shell velocities, shape (nt, N) or (N,)

    Returns
    -------
    np.ndarray or float
        Total energy at each time
    """
    E_n = compute_shell_energy(u_shells)
    if E_n.ndim == 1:
        return np.sum(E_n)
    return np.sum(E_n, axis=1)


def compute_dissipation_shells(
    u_shells: np.ndarray, k_n: np.ndarray, nu: float
) -> np.ndarray:
    """Compute dissipation rate epsilon = 2 nu sum_n k_n^2 E_n.

    Parameters
    ----------
    u_shells : np.ndarray
        Complex shell velocities, shape (nt, N) or (N,)
    k_n : np.ndarray
        Wavenumbers for each shell, shape (N,)
    nu : float
        Viscosity

    Returns
    -------
    np.ndarray or float
        Dissipation at each time
    """
    E_n = compute_shell_energy(u_shells)
    if E_n.ndim == 1:
        return 2 * nu * np.sum(k_n**2 * E_n)
    return 2 * nu * np.sum(k_n**2 * E_n, axis=1)


def compute_energy_flux(u_shells: np.ndarray, k_n: np.ndarray, lambda_: float) -> np.ndarray:
    """Compute energy flux proxy across shells.

    Standard shell model flux definition (simplified):
    Pi_n ~ Im(u_{n+1} * u_n^* * u_{n-1}^*) * k_n

    Parameters
    ----------
    u_shells : np.ndarray
        Complex shell velocities, shape (nt, N) or (N,)
    k_n : np.ndarray
        Wavenumbers, shape (N,)
    lambda_ : float
        Shell spacing ratio

    Returns
    -------
    np.ndarray
        Flux at each shell (averaged over time if 2D input)
    """
    single = u_shells.ndim == 1
    if single:
        u_shells = u_shells[np.newaxis, :]

    N = u_shells.shape[1]
    nt = u_shells.shape[0]

    # Compute flux at each shell (excluding boundaries)
    flux = np.zeros((nt, N))
    for n in range(1, N - 1):
        # Triadic interaction proxy
        flux[:, n] = np.imag(
            u_shells[:, n + 1] * np.conj(u_shells[:, n]) * np.conj(u_shells[:, n - 1])
        ) * k_n[n]

    if single:
        return flux[0]
    return flux


def compute_mean_flux(flux: np.ndarray) -> float:
    """Compute time-averaged total flux.

    Parameters
    ----------
    flux : np.ndarray
        Flux array, shape (nt, N) or (N,)

    Returns
    -------
    float
        Mean total flux
    """
    if flux.ndim == 1:
        return float(np.mean(np.abs(flux)))
    return float(np.mean(np.sum(np.abs(flux), axis=1)))


def compute_intermittency(u_shells: np.ndarray) -> dict:
    """Compute intermittency proxies.

    Parameters
    ----------
    u_shells : np.ndarray
        Complex shell velocities, shape (nt, N)

    Returns
    -------
    dict
        Flatness and other intermittency measures
    """
    if u_shells.ndim == 1:
        u_shells = u_shells[np.newaxis, :]

    # Shell-to-shell "increments" proxy: ratio of neighboring shells
    N = u_shells.shape[1]

    # Compute flatness of |u_n| across time
    magnitudes = np.abs(u_shells)
    mean_mag = np.mean(magnitudes, axis=0)
    std_mag = np.std(magnitudes, axis=0)

    # Flatness (kurtosis) per shell
    with np.errstate(divide="ignore", invalid="ignore"):
        flatness = np.mean((magnitudes - mean_mag) ** 4, axis=0) / (std_mag**4 + 1e-14)

    # Overall intermittency measure: mean flatness in inertial range
    inertial_start = max(2, N // 6)
    inertial_end = min(N - 2, 2 * N // 3)
    mean_flatness = float(np.mean(flatness[inertial_start:inertial_end]))

    return {
        "flatness_per_shell": flatness.tolist(),
        "mean_inertial_flatness": mean_flatness,
    }


def compute_cascade_metrics(
    u_shells: np.ndarray,
    k_n: np.ndarray,
    nu: float,
    lambda_: float,
) -> dict:
    """Compute all cascade-related metrics.

    Parameters
    ----------
    u_shells : np.ndarray
        Shell velocities, shape (nt, N)
    k_n : np.ndarray
        Wavenumbers
    nu : float
        Viscosity
    lambda_ : float
        Shell spacing ratio

    Returns
    -------
    dict
        All cascade metrics
    """
    results = {}

    # Energy
    E_total = compute_total_energy(u_shells)
    E_per_shell = compute_shell_energy(u_shells)
    results["total_energy"] = E_total.tolist() if hasattr(E_total, "tolist") else float(E_total)
    results["mean_energy"] = float(np.mean(E_total))

    # Dissipation
    diss = compute_dissipation_shells(u_shells, k_n, nu)
    results["dissipation"] = diss.tolist() if hasattr(diss, "tolist") else float(diss)
    results["mean_dissipation"] = float(np.mean(diss))

    # Flux
    flux = compute_energy_flux(u_shells, k_n, lambda_)
    results["flux"] = flux.tolist() if hasattr(flux[0], "tolist") else flux.tolist()
    results["mean_flux"] = compute_mean_flux(flux)

    # Time-averaged spectrum
    results["energy_spectrum"] = np.mean(E_per_shell, axis=0).tolist()

    # Intermittency
    intermittency = compute_intermittency(u_shells)
    results.update(intermittency)

    return results
