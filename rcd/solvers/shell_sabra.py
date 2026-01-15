"""Sabra shell model solver.

The Sabra model is a simplified model of turbulent energy cascade.
Complex shell velocities u_n evolve according to triadic interactions.

Numerical Stability Note
------------------------
At low viscosity (nu < 1e-6), the cascade can produce extreme amplification
that exceeds numerical resolution. This is INFORMATIVE, not erroneous—it
indicates parameter regimes where the cascade outruns numerical control.
The solver detects and reports such events cleanly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from numpy.random import default_rng
from tqdm import tqdm

from ..registry.schema import RCDConfig, ShellSabraParams
from ..registry.run_registry import RunRegistry
from ..perturbations.protocols import apply_perturbation, get_injection_index
from ..metrics.recoverability import compute_divergence_L2, compute_recoverability_score, compute_return_time
from ..metrics.cascade import compute_cascade_metrics
from ..metrics.coherence import compute_coherence_metrics
from ..metrics.definitions import NumericalStatus
from ..utils.io import save_arrays
from ..utils.logging import logger
from ..viz.fig_recoverability_curves import plot_recoverability_curves
from ..viz.fig_cascade_vs_coherence import plot_cascade_vs_coherence


@dataclass
class IntegrationResult:
    """Container for integration results with stability status.

    Attributes
    ----------
    t : np.ndarray
        Time points (may be truncated if instability occurred)
    u : np.ndarray
        Solution array, shape (n_times, N)
    status : NumericalStatus
        Numerical stability status with termination info
    """
    t: np.ndarray
    u: np.ndarray
    status: NumericalStatus


class SabraShellSolver:
    """Sabra shell model solver.

    The Sabra model equations:
    du_n/dt = i * k_n * (a * u_{n+2} * conj(u_{n+1})
                       + b * u_{n+1} * conj(u_{n-1})
                       - c * u_{n-1} * u_{n-2})
              - nu * k_n^2 * u_n + f_n

    where a + b + c = 0 for energy conservation (inviscid case).
    Standard choice: a = 1, b = -epsilon, c = -(1-epsilon) with epsilon = 0.5
    """

    def __init__(self, params: ShellSabraParams, seed: int = 42):
        self.params = params
        self.rng = default_rng(seed)

        self.N = params.N
        self.k0 = params.k0
        self.lambda_ = params.lambda_
        self.nu = params.nu

        # Wavenumbers k_n = k0 * lambda^n
        self.k_n = self.k0 * (self.lambda_ ** np.arange(self.N))

        # Sabra coefficients (standard choice)
        epsilon = 0.5
        self.a = 1.0
        self.b = -epsilon
        self.c = -(1.0 - epsilon)

        # Forcing
        self.forcing_amplitude = params.forcing_amplitude
        self.forcing_shells = params.forcing_shells

    def _compute_forcing(self, t: float) -> np.ndarray:
        """Compute forcing term."""
        f = np.zeros(self.N, dtype=complex)
        for n in self.forcing_shells:
            if n < self.N:
                # Constant forcing on low shells
                f[n] = self.forcing_amplitude * (1 + 0j)
        return f

    def _compute_rhs(self, u: np.ndarray, t: float) -> np.ndarray:
        """Compute RHS of Sabra model."""
        rhs = np.zeros(self.N, dtype=complex)

        for n in range(self.N):
            # Nonlinear terms with boundary handling
            term1 = 0j
            term2 = 0j
            term3 = 0j

            if n + 2 < self.N and n + 1 < self.N:
                # a * k_n * u_{n+2} * conj(u_{n+1})
                term1 = self.a * u[n + 2] * np.conj(u[n + 1])

            if n + 1 < self.N and n - 1 >= 0:
                # b * k_n * u_{n+1} * conj(u_{n-1})
                term2 = self.b * u[n + 1] * np.conj(u[n - 1])

            if n - 1 >= 0 and n - 2 >= 0:
                # c * k_n * u_{n-1} * u_{n-2}
                term3 = self.c * u[n - 1] * u[n - 2]

            nonlinear = 1j * self.k_n[n] * (term1 + term2 - term3)

            # Dissipation
            dissipation = -self.nu * self.k_n[n] ** 2 * u[n]

            rhs[n] = nonlinear + dissipation

        # Add forcing
        rhs += self._compute_forcing(t)

        return rhs

    def _rk4_step(self, u: np.ndarray, t: float, dt: float) -> np.ndarray:
        """Single RK4 time step."""
        k1 = self._compute_rhs(u, t)
        k2 = self._compute_rhs(u + 0.5 * dt * k1, t + 0.5 * dt)
        k3 = self._compute_rhs(u + 0.5 * dt * k2, t + 0.5 * dt)
        k4 = self._compute_rhs(u + dt * k3, t + dt)
        return u + (dt / 6) * (k1 + 2 * k2 + 2 * k3 + k4)

    def get_initial_condition(self) -> np.ndarray:
        """Generate initial condition.

        Small random perturbation with energy concentrated in large scales.
        """
        u0 = np.zeros(self.N, dtype=complex)
        for n in range(min(5, self.N)):
            amplitude = 0.1 / (1 + n)
            phase = self.rng.uniform(0, 2 * np.pi)
            u0[n] = amplitude * np.exp(1j * phase)
        return u0

    def _check_stability(self, u: np.ndarray) -> bool:
        """Check if solution contains NaN or Inf values.

        Returns True if solution is stable (finite), False otherwise.
        """
        return np.isfinite(u).all()

    def integrate(
        self,
        u0: np.ndarray,
        t0: float,
        t1: float,
        dt: float,
        save_stride: int,
    ) -> IntegrationResult:
        """Integrate from t0 to t1 with instability detection.

        Parameters
        ----------
        u0 : np.ndarray
            Initial condition (complex, shape N)
        t0, t1 : float
            Start and end times
        dt : float
            Time step
        save_stride : int
            Save every N steps

        Returns
        -------
        IntegrationResult
            Contains t_saved, u_saved, and NumericalStatus.
            If instability is detected, arrays are truncated to valid data.
        """
        n_steps = int((t1 - t0) / dt)
        n_saved = n_steps // save_stride + 1

        t_saved = np.zeros(n_saved)
        u_saved = np.zeros((n_saved, self.N), dtype=complex)

        u = u0.copy()
        t = t0
        save_idx = 0

        t_saved[0] = t
        u_saved[0] = u

        # Track instability
        terminated_early = False
        termination_time = None
        termination_reason = "completed"
        termination_message = "Integration completed successfully."

        for step in tqdm(range(1, n_steps + 1), desc="Sabra Shell", leave=False):
            u = self._rk4_step(u, t, dt)
            t = t0 + step * dt

            # Check for numerical instability
            if not self._check_stability(u):
                terminated_early = True
                termination_time = t
                termination_reason = "numerical_instability"
                termination_message = (
                    f"Numerical instability (NaN/Inf) detected at t={t:.4f}. "
                    f"This indicates cascade amplification exceeds numerical resolution "
                    f"at nu={self.nu:.2e}. Partial results preserved."
                )
                logger.warn(termination_message)
                break

            if step % save_stride == 0:
                save_idx += 1
                if save_idx < n_saved:
                    t_saved[save_idx] = t
                    u_saved[save_idx] = u

        # Truncate arrays to valid data if terminated early
        if terminated_early:
            valid_idx = save_idx + 1  # Include last valid save
            t_saved = t_saved[:valid_idx]
            u_saved = u_saved[:valid_idx]

        status = NumericalStatus(
            stable=not terminated_early,
            termination_reason=termination_reason,
            termination_time=termination_time,
            message=termination_message,
        )

        return IntegrationResult(t=t_saved, u=u_saved, status=status)


def run_shell_sabra(config: RCDConfig, registry: RunRegistry) -> dict:
    """Run Sabra shell model simulation.

    Parameters
    ----------
    config : RCDConfig
        Full configuration
    registry : RunRegistry
        Run registry for saving outputs

    Returns
    -------
    dict
        Results summary including numerical stability status
    """
    params = ShellSabraParams(**config.model.params)
    solver = SabraShellSolver(params, seed=config.run.seed)

    logger.info(f"Running Sabra Shell: N={params.N}, nu={params.nu}")

    # Generate initial condition
    u0 = solver.get_initial_condition()

    # Run baseline
    logger.info("Running baseline trajectory...")
    baseline_result = solver.integrate(
        u0,
        config.time.t0,
        config.time.t1,
        config.time.dt,
        config.time.save_stride,
    )
    t = baseline_result.t
    u_baseline = baseline_result.u
    baseline_status = baseline_result.status

    # Initialize results with numerical status
    results = {
        "numerical_status": {
            "baseline_stable": baseline_status.stable,
            "baseline_termination_reason": baseline_status.termination_reason,
            "baseline_termination_time": baseline_status.termination_time,
            "baseline_message": baseline_status.message,
        }
    }

    # Check if baseline terminated early
    if not baseline_status.stable:
        logger.warn(f"Baseline trajectory unstable: {baseline_status.message}")

    # Apply perturbation and run perturbed trajectory
    inject_idx = get_injection_index(t, config.perturbation.t_inject)

    # Handle case where injection time is beyond available data
    if inject_idx >= len(t):
        inject_idx = len(t) - 1
        logger.warn(f"Injection time beyond available data, using t={t[inject_idx]:.3f}")

    logger.info(f"Perturbation at t={t[inject_idx]:.3f} (index {inject_idx})")

    if config.perturbation.enabled and inject_idx < len(u_baseline):
        u_at_inject = u_baseline[inject_idx].copy()
        u_perturbed = apply_perturbation(
            u_at_inject,
            config.perturbation,
            solver.rng,
        )

        logger.info("Running perturbed trajectory...")
        pert_result = solver.integrate(
            u_perturbed,
            t[inject_idx],
            config.time.t1,
            config.time.dt,
            config.time.save_stride,
        )
        t_pert = pert_result.t
        u_pert_trajectory = pert_result.u
        pert_status = pert_result.status

        # Add perturbed trajectory status
        results["numerical_status"]["perturbed_stable"] = pert_status.stable
        results["numerical_status"]["perturbed_termination_reason"] = pert_status.termination_reason
        results["numerical_status"]["perturbed_termination_time"] = pert_status.termination_time
        results["numerical_status"]["perturbed_message"] = pert_status.message

        if not pert_status.stable:
            logger.warn(f"Perturbed trajectory unstable: {pert_status.message}")

        # Align perturbed trajectory with baseline time array
        # Use minimum of available lengths
        min_len = min(len(u_baseline), inject_idx + len(u_pert_trajectory))
        u_pert = np.zeros((min_len, u_baseline.shape[1]), dtype=complex)
        u_pert[:inject_idx + 1] = u_baseline[:inject_idx + 1]

        remaining = min_len - inject_idx
        u_pert[inject_idx:] = u_pert_trajectory[:remaining]

        # Truncate baseline to match if needed
        if min_len < len(u_baseline):
            t = t[:min_len]
            u_baseline = u_baseline[:min_len]
    else:
        u_pert = u_baseline.copy()
        results["numerical_status"]["perturbed_stable"] = baseline_status.stable
        results["numerical_status"]["perturbed_termination_reason"] = baseline_status.termination_reason
        results["numerical_status"]["perturbed_termination_time"] = baseline_status.termination_time
        results["numerical_status"]["perturbed_message"] = "No perturbation applied"

    # Save arrays
    save_arrays(
        registry.get_array_path(),
        t=t,
        k_n=solver.k_n,
        u_shells_baseline=u_baseline,
        u_shells_pert=u_pert,
    )

    # Compute metrics (only if we have enough data)
    logger.info("Computing metrics...")

    # Recoverability
    D_L2 = compute_divergence_L2(u_baseline, u_pert)
    results["D_L2"] = D_L2.tolist()

    # Ensure inject_idx is valid for truncated data
    if inject_idx >= len(D_L2):
        inject_idx = len(D_L2) - 1

    recov = compute_recoverability_score(D_L2, inject_idx)
    results.update(recov)

    return_time = compute_return_time(
        D_L2, t, inject_idx, config.metrics.tolerances.recovery
    )
    results["return_time"] = return_time
    results["inject_idx"] = inject_idx
    results["inject_time"] = float(t[inject_idx])

    # Cascade metrics
    cascade = compute_cascade_metrics(
        u_baseline, solver.k_n, params.nu, params.lambda_
    )
    results.update(cascade)

    # Coherence metrics
    coherence = compute_coherence_metrics(u_baseline)
    results.update(coherence)

    # Generate figures (only if we have valid data)
    if len(t) > 1:
        logger.info("Generating figures...")
        arrays = {
            "t": t,
            "u_shells_baseline": u_baseline,
            "u_shells_pert": u_pert,
        }
        plot_recoverability_curves(
            {"t": t, "u_baseline": u_baseline, "u_pert": u_pert},
            results,
            registry.get_figure_path("recoverability_curves"),
        )
        plot_cascade_vs_coherence(
            arrays, results, registry.get_figure_path("cascade_vs_coherence")
        )
    else:
        logger.warn("Insufficient data for figures (integration terminated too early)")

    return results
