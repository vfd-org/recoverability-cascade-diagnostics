"""Perturbation protocols for recoverability analysis."""

from __future__ import annotations

import numpy as np
from numpy.random import Generator

from ..registry.schema import PerturbationConfig


def apply_perturbation(
    u: np.ndarray,
    config: PerturbationConfig,
    rng: Generator,
    L: float = 2 * np.pi,
) -> np.ndarray:
    """Apply perturbation to field u according to config.

    Parameters
    ----------
    u : np.ndarray
        Field to perturb (1D real, 1D complex, or 2D real)
    config : PerturbationConfig
        Perturbation configuration
    rng : Generator
        NumPy random generator for reproducibility
    L : float
        Domain length for spatial perturbations

    Returns
    -------
    np.ndarray
        Perturbed field
    """
    if not config.enabled:
        return u.copy()

    # Compute reference norm for relative amplitude
    if np.iscomplexobj(u):
        ref_norm = np.sqrt(np.sum(np.abs(u) ** 2))
    else:
        ref_norm = np.linalg.norm(u)

    # Determine actual amplitude
    if config.target == "relative":
        amplitude = config.amplitude * ref_norm
    else:
        amplitude = config.amplitude

    if config.kind == "additive_noise":
        return _additive_noise(u, amplitude, rng)
    elif config.kind == "spectral_band":
        return _spectral_band(u, amplitude, config.band, rng)
    elif config.kind == "localized_bump":
        return _localized_bump(u, amplitude, config.bump_center, config.bump_width, L)
    else:
        raise ValueError(f"Unknown perturbation kind: {config.kind}")


def _additive_noise(
    u: np.ndarray, amplitude: float, rng: Generator
) -> np.ndarray:
    """Add Gaussian noise to field."""
    if np.iscomplexobj(u):
        noise = rng.standard_normal(u.shape) + 1j * rng.standard_normal(u.shape)
        noise = noise / np.sqrt(2)  # Normalize complex noise
    else:
        noise = rng.standard_normal(u.shape)

    # Normalize to unit norm and scale
    noise = noise / np.linalg.norm(noise) * amplitude
    return u + noise


def _spectral_band(
    u: np.ndarray, amplitude: float, band: tuple[int, int] | None, rng: Generator
) -> np.ndarray:
    """Inject perturbation only in specified Fourier band."""
    if band is None:
        band = (1, min(10, u.shape[-1] // 4))

    k_min, k_max = band

    if u.ndim == 1:
        n = len(u)
        if np.iscomplexobj(u):
            # Shell model: perturb specific shells
            noise = np.zeros_like(u)
            for k in range(k_min, min(k_max + 1, n)):
                noise[k] = (rng.standard_normal() + 1j * rng.standard_normal()) / np.sqrt(2)
            noise = noise / (np.linalg.norm(noise) + 1e-12) * amplitude
            return u + noise
        else:
            # Real 1D field
            u_hat = np.fft.rfft(u)
            noise_hat = np.zeros_like(u_hat)
            for k in range(k_min, min(k_max + 1, len(u_hat))):
                noise_hat[k] = (
                    rng.standard_normal() + 1j * rng.standard_normal()
                ) / np.sqrt(2)
            noise = np.fft.irfft(noise_hat, n=n)
            noise = noise / (np.linalg.norm(noise) + 1e-12) * amplitude
            return u + noise
    elif u.ndim == 2:
        # 2D real field
        ny, nx = u.shape
        u_hat = np.fft.rfft2(u)
        noise_hat = np.zeros_like(u_hat)

        kx = np.fft.rfftfreq(nx, d=1.0 / nx)
        ky = np.fft.fftfreq(ny, d=1.0 / ny)
        KX, KY = np.meshgrid(kx, ky)
        K = np.sqrt(KX**2 + KY**2)

        mask = (K >= k_min) & (K <= k_max)
        n_modes = np.sum(mask)
        if n_modes > 0:
            noise_hat[mask] = (
                rng.standard_normal(n_modes) + 1j * rng.standard_normal(n_modes)
            ) / np.sqrt(2)
        noise = np.fft.irfft2(noise_hat, s=(ny, nx))
        noise = noise / (np.linalg.norm(noise) + 1e-12) * amplitude
        return u + noise
    else:
        raise ValueError(f"Unsupported array dimension: {u.ndim}")


def _localized_bump(
    u: np.ndarray,
    amplitude: float,
    center: float | None,
    width: float | None,
    L: float,
) -> np.ndarray:
    """Add Gaussian bump in physical space."""
    if u.ndim == 1:
        n = len(u)
        x = np.linspace(0, L, n, endpoint=False)
        if center is None:
            center = L / 2
        if width is None:
            width = L / 20

        bump = np.exp(-((x - center) ** 2) / (2 * width**2))
        bump = bump / np.linalg.norm(bump) * amplitude
        return u + bump
    elif u.ndim == 2:
        ny, nx = u.shape
        x = np.linspace(0, L, nx, endpoint=False)
        y = np.linspace(0, L, ny, endpoint=False)
        X, Y = np.meshgrid(x, y)

        if center is None:
            cx, cy = L / 2, L / 2
        else:
            cx, cy = center, center
        if width is None:
            width = L / 20

        bump = np.exp(-((X - cx) ** 2 + (Y - cy) ** 2) / (2 * width**2))
        bump = bump / np.linalg.norm(bump) * amplitude
        return u + bump
    else:
        raise ValueError(f"Unsupported array dimension: {u.ndim}")


def get_injection_index(t_array: np.ndarray, t_inject: float) -> int:
    """Find index nearest to injection time."""
    return int(np.argmin(np.abs(t_array - t_inject)))
