"""1D viscous Burgers equation solver.

PDE: u_t + u * u_x = nu * u_xx on periodic domain.

Uses pseudo-spectral method with RK4 time stepping.
"""

from __future__ import annotations

import numpy as np
from numpy.random import default_rng
from tqdm import tqdm

from ..registry.schema import RCDConfig, Burgers1DParams
from ..registry.run_registry import RunRegistry
from ..perturbations.protocols import apply_perturbation, get_injection_index
from ..metrics.recoverability import compute_all_metrics
from ..utils.io import save_arrays
from ..utils.logging import logger
from ..viz.fig_recoverability_curves import plot_recoverability_curves


def get_initial_condition(
    x: np.ndarray, kind: str, rng: np.random.Generator
) -> np.ndarray:
    """Generate initial condition.

    Parameters
    ----------
    x : np.ndarray
        Spatial grid
    kind : str
        Type of initial condition
    rng : Generator
        Random generator

    Returns
    -------
    np.ndarray
        Initial u field
    """
    if kind == "sine_mix":
        # Superposition of sine waves
        u0 = np.sin(x) + 0.5 * np.sin(2 * x) + 0.25 * np.sin(3 * x)
    elif kind == "gaussian":
        # Gaussian bump
        L = x[-1] - x[0]
        u0 = np.exp(-((x - L / 2) ** 2) / (L / 10) ** 2)
    elif kind == "step":
        # Smoothed step function
        L = x[-1] - x[0]
        u0 = 0.5 * (1 + np.tanh(10 * (x - L / 4) / L))
        u0 -= 0.5 * (1 + np.tanh(10 * (x - 3 * L / 4) / L))
    elif kind == "random":
        # Band-limited random
        nx = len(x)
        u_hat = np.zeros(nx // 2 + 1, dtype=complex)
        k_max = min(20, nx // 4)
        phases = rng.uniform(0, 2 * np.pi, k_max)
        amplitudes = 1.0 / (1 + np.arange(k_max))
        u_hat[1 : k_max + 1] = amplitudes * np.exp(1j * phases)
        u0 = np.fft.irfft(u_hat, n=nx)
    else:
        raise ValueError(f"Unknown initial condition: {kind}")

    return u0


class Burgers1DSolver:
    """Pseudo-spectral solver for 1D viscous Burgers equation."""

    def __init__(self, params: Burgers1DParams, seed: int = 42):
        self.params = params
        self.rng = default_rng(seed)

        # Grid setup
        self.nx = params.nx
        self.L = params.L * np.pi  # Convert to actual length
        self.dx = self.L / self.nx
        self.x = np.linspace(0, self.L, self.nx, endpoint=False)

        # Wavenumbers for spectral derivatives
        self.k = np.fft.rfftfreq(self.nx, d=self.dx / (2 * np.pi))

        # Dealiasing mask (2/3 rule)
        if params.dealias:
            k_max = self.nx // 3
            self.dealias_mask = np.abs(self.k) <= k_max
        else:
            self.dealias_mask = np.ones_like(self.k, dtype=bool)

        self.nu = params.nu

    def _compute_rhs(self, u: np.ndarray) -> np.ndarray:
        """Compute RHS: -u*u_x + nu*u_xx."""
        u_hat = np.fft.rfft(u)

        # Apply dealiasing
        u_hat_dealias = u_hat * self.dealias_mask

        # Compute u_x spectrally
        ux_hat = 1j * self.k * u_hat_dealias
        ux = np.fft.irfft(ux_hat, n=self.nx)

        # Compute u_xx spectrally
        uxx_hat = -self.k**2 * u_hat_dealias
        uxx = np.fft.irfft(uxx_hat, n=self.nx)

        # Nonlinear term (in physical space for dealiasing)
        u_dealias = np.fft.irfft(u_hat_dealias, n=self.nx)
        nonlinear = -u_dealias * ux

        # Add viscous term
        rhs = nonlinear + self.nu * uxx

        return rhs

    def _rk4_step(self, u: np.ndarray, dt: float) -> np.ndarray:
        """Single RK4 time step."""
        k1 = self._compute_rhs(u)
        k2 = self._compute_rhs(u + 0.5 * dt * k1)
        k3 = self._compute_rhs(u + 0.5 * dt * k2)
        k4 = self._compute_rhs(u + dt * k3)
        return u + (dt / 6) * (k1 + 2 * k2 + 2 * k3 + k4)

    def integrate(
        self,
        u0: np.ndarray,
        t0: float,
        t1: float,
        dt: float,
        save_stride: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Integrate from t0 to t1.

        Parameters
        ----------
        u0 : np.ndarray
            Initial condition
        t0, t1 : float
            Start and end times
        dt : float
            Time step
        save_stride : int
            Save every N steps

        Returns
        -------
        t_saved : np.ndarray
            Saved time points
        u_saved : np.ndarray
            Saved solution, shape (n_saved, nx)
        """
        n_steps = int((t1 - t0) / dt)
        n_saved = n_steps // save_stride + 1

        t_saved = np.zeros(n_saved)
        u_saved = np.zeros((n_saved, self.nx))

        u = u0.copy()
        t = t0
        save_idx = 0

        t_saved[0] = t
        u_saved[0] = u

        for step in tqdm(range(1, n_steps + 1), desc="Burgers1D", leave=False):
            u = self._rk4_step(u, dt)
            t = t0 + step * dt

            if step % save_stride == 0:
                save_idx += 1
                if save_idx < n_saved:
                    t_saved[save_idx] = t
                    u_saved[save_idx] = u

        return t_saved, u_saved


def run_burgers1d(config: RCDConfig, registry: RunRegistry) -> dict:
    """Run Burgers 1D simulation.

    Parameters
    ----------
    config : RCDConfig
        Full configuration
    registry : RunRegistry
        Run registry for saving outputs

    Returns
    -------
    dict
        Results summary
    """
    params = Burgers1DParams(**config.model.params)
    solver = Burgers1DSolver(params, seed=config.run.seed)

    logger.info(f"Running Burgers1D: nx={params.nx}, nu={params.nu}")

    # Generate initial condition
    u0 = get_initial_condition(solver.x, params.init_condition, solver.rng)

    # Run baseline
    logger.info("Running baseline trajectory...")
    t, u_baseline = solver.integrate(
        u0,
        config.time.t0,
        config.time.t1,
        config.time.dt,
        config.time.save_stride,
    )

    # Apply perturbation and run perturbed trajectory
    inject_idx = get_injection_index(t, config.perturbation.t_inject)
    logger.info(f"Perturbation at t={t[inject_idx]:.3f} (index {inject_idx})")

    if config.perturbation.enabled:
        # Perturb at injection time
        u_at_inject = u_baseline[inject_idx].copy()
        u_perturbed = apply_perturbation(
            u_at_inject,
            config.perturbation,
            solver.rng,
            L=solver.L,
        )

        # Continue from perturbed state
        logger.info("Running perturbed trajectory...")
        t_pert, u_pert_trajectory = solver.integrate(
            u_perturbed,
            t[inject_idx],
            config.time.t1,
            config.time.dt,
            config.time.save_stride,
        )

        # Combine with baseline before injection
        u_pert = np.zeros_like(u_baseline)
        u_pert[: inject_idx + 1] = u_baseline[: inject_idx + 1]
        u_pert[inject_idx:] = u_pert_trajectory[: len(u_baseline) - inject_idx]
    else:
        u_pert = u_baseline.copy()

    # Save arrays
    save_arrays(
        registry.get_array_path(),
        t=t,
        x=solver.x,
        u_baseline=u_baseline,
        u_pert=u_pert,
    )

    # Compute metrics
    logger.info("Computing metrics...")
    metrics = compute_all_metrics(
        u_baseline,
        u_pert,
        t,
        inject_idx,
        config.metrics,
        nu=params.nu,
        dx=solver.dx,
    )
    metrics["inject_idx"] = inject_idx
    metrics["inject_time"] = float(t[inject_idx])

    # Generate figure
    logger.info("Generating figures...")
    arrays = {"t": t, "u_baseline": u_baseline, "u_pert": u_pert}
    plot_recoverability_curves(
        arrays, metrics, registry.get_figure_path("recoverability_curves")
    )

    return metrics
