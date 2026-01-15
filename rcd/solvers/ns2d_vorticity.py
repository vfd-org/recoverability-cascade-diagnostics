"""2D incompressible Navier-Stokes solver using vorticity-streamfunction formulation.

PDE: omega_t + u . grad(omega) = nu * laplacian(omega) + f - alpha * omega

where:
- omega is vorticity
- psi is streamfunction: laplacian(psi) = -omega
- u = (psi_y, -psi_x)
- f is forcing
- alpha is optional linear drag

Uses pseudo-spectral method with RK4 time stepping on periodic domain.
"""

from __future__ import annotations

import numpy as np
from numpy.random import default_rng
from tqdm import tqdm

from ..registry.schema import RCDConfig, NS2DParams
from ..registry.run_registry import RunRegistry
from ..perturbations.protocols import apply_perturbation, get_injection_index
from ..metrics.recoverability import compute_all_metrics
from ..utils.io import save_arrays
from ..utils.logging import logger
from ..viz.fig_recoverability_curves import plot_recoverability_curves


class NS2DVorticitySolver:
    """2D Navier-Stokes solver in vorticity-streamfunction form."""

    def __init__(self, params: NS2DParams, seed: int = 42):
        self.params = params
        self.rng = default_rng(seed)

        self.N = params.N
        self.L = params.L * np.pi
        self.nu = params.nu
        self.alpha = params.alpha

        # Grid
        self.dx = self.L / self.N
        x = np.linspace(0, self.L, self.N, endpoint=False)
        self.X, self.Y = np.meshgrid(x, x)

        # Wavenumbers
        kx = np.fft.fftfreq(self.N, d=self.dx / (2 * np.pi))
        ky = np.fft.fftfreq(self.N, d=self.dx / (2 * np.pi))
        self.KX, self.KY = np.meshgrid(kx, ky)
        self.K2 = self.KX**2 + self.KY**2
        self.K = np.sqrt(self.K2)

        # Avoid division by zero at k=0
        self.K2_inv = np.zeros_like(self.K2)
        self.K2_inv[self.K2 > 0] = 1.0 / self.K2[self.K2 > 0]

        # Dealiasing mask (2/3 rule)
        k_max = self.N // 3
        self.dealias_mask = (np.abs(self.KX) <= k_max) & (np.abs(self.KY) <= k_max)

        # Forcing setup
        self.forcing_type = params.forcing_type
        self.forcing_amplitude = params.forcing_amplitude
        self.forcing_k_min = params.forcing_k_min
        self.forcing_k_max = params.forcing_k_max
        self._setup_forcing()

    def _setup_forcing(self) -> None:
        """Setup forcing pattern."""
        if self.forcing_type == "band_limited":
            # Force in a band of wavenumbers
            self.forcing_mask = (self.K >= self.forcing_k_min) & (
                self.K <= self.forcing_k_max
            )
            # Count modes for normalization
            self.n_forcing_modes = np.sum(self.forcing_mask)
        else:
            self.forcing_mask = np.zeros_like(self.K, dtype=bool)
            self.n_forcing_modes = 0

    def _compute_forcing(self, t: float) -> np.ndarray:
        """Compute forcing in Fourier space."""
        if self.n_forcing_modes == 0:
            return np.zeros((self.N, self.N))

        # Random phases for stochastic forcing
        f_hat = np.zeros((self.N, self.N), dtype=complex)
        if self.forcing_type == "band_limited":
            phases = self.rng.uniform(0, 2 * np.pi, (self.N, self.N))
            f_hat[self.forcing_mask] = (
                self.forcing_amplitude
                * np.exp(1j * phases[self.forcing_mask])
                / np.sqrt(self.n_forcing_modes)
            )

        return np.real(np.fft.ifft2(f_hat))

    def _omega_to_psi(self, omega_hat: np.ndarray) -> np.ndarray:
        """Solve Poisson equation: laplacian(psi) = -omega."""
        # psi_hat = omega_hat / K^2
        return omega_hat * self.K2_inv

    def _compute_velocity(self, psi_hat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute velocity from streamfunction.

        u = psi_y, v = -psi_x
        """
        u_hat = 1j * self.KY * psi_hat
        v_hat = -1j * self.KX * psi_hat
        u = np.real(np.fft.ifft2(u_hat * self.dealias_mask))
        v = np.real(np.fft.ifft2(v_hat * self.dealias_mask))
        return u, v

    def _compute_rhs(self, omega: np.ndarray, t: float) -> np.ndarray:
        """Compute RHS: -u.grad(omega) + nu*laplacian(omega) - alpha*omega + f."""
        omega_hat = np.fft.fft2(omega)
        omega_hat = omega_hat * self.dealias_mask

        # Streamfunction and velocity
        psi_hat = self._omega_to_psi(omega_hat)
        u, v = self._compute_velocity(psi_hat)

        # Gradient of omega
        domega_dx_hat = 1j * self.KX * omega_hat
        domega_dy_hat = 1j * self.KY * omega_hat
        domega_dx = np.real(np.fft.ifft2(domega_dx_hat))
        domega_dy = np.real(np.fft.ifft2(domega_dy_hat))

        # Advection term
        advection = u * domega_dx + v * domega_dy

        # Laplacian (diffusion)
        laplacian_omega = np.real(np.fft.ifft2(-self.K2 * omega_hat))

        # Forcing
        forcing = self._compute_forcing(t)

        # RHS
        rhs = -advection + self.nu * laplacian_omega - self.alpha * omega + forcing

        return rhs

    def _rk4_step(self, omega: np.ndarray, t: float, dt: float) -> np.ndarray:
        """Single RK4 time step."""
        k1 = self._compute_rhs(omega, t)
        k2 = self._compute_rhs(omega + 0.5 * dt * k1, t + 0.5 * dt)
        k3 = self._compute_rhs(omega + 0.5 * dt * k2, t + 0.5 * dt)
        k4 = self._compute_rhs(omega + dt * k3, t + dt)
        return omega + (dt / 6) * (k1 + 2 * k2 + 2 * k3 + k4)

    def get_initial_condition(self) -> np.ndarray:
        """Generate initial vorticity field."""
        # Band-limited random vorticity
        omega_hat = np.zeros((self.N, self.N), dtype=complex)
        k_init_max = min(10, self.N // 4)
        init_mask = (self.K > 0) & (self.K <= k_init_max)

        phases = self.rng.uniform(0, 2 * np.pi, (self.N, self.N))
        amplitudes = np.exp(-self.K2 / (2 * k_init_max**2))
        omega_hat[init_mask] = amplitudes[init_mask] * np.exp(1j * phases[init_mask])

        omega = np.real(np.fft.ifft2(omega_hat))
        # Normalize
        omega = omega / np.std(omega) * 0.5

        return omega

    def integrate(
        self,
        omega0: np.ndarray,
        t0: float,
        t1: float,
        dt: float,
        save_stride: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Integrate from t0 to t1.

        Parameters
        ----------
        omega0 : np.ndarray
            Initial vorticity, shape (N, N)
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
        omega_saved : np.ndarray
            Saved vorticity, shape (n_saved, N, N)
        """
        n_steps = int((t1 - t0) / dt)
        n_saved = n_steps // save_stride + 1

        t_saved = np.zeros(n_saved)
        omega_saved = np.zeros((n_saved, self.N, self.N))

        omega = omega0.copy()
        t = t0
        save_idx = 0

        t_saved[0] = t
        omega_saved[0] = omega

        for step in tqdm(range(1, n_steps + 1), desc="NS2D", leave=False):
            omega = self._rk4_step(omega, t, dt)
            t = t0 + step * dt

            if step % save_stride == 0:
                save_idx += 1
                if save_idx < n_saved:
                    t_saved[save_idx] = t
                    omega_saved[save_idx] = omega

        return t_saved, omega_saved

    def compute_energy(self, omega: np.ndarray) -> float:
        """Compute kinetic energy E = 0.5 * integral(|u|^2)."""
        omega_hat = np.fft.fft2(omega)
        psi_hat = self._omega_to_psi(omega_hat)
        u, v = self._compute_velocity(psi_hat)
        return 0.5 * np.mean(u**2 + v**2) * self.L**2

    def compute_enstrophy(self, omega: np.ndarray) -> float:
        """Compute enstrophy Z = 0.5 * integral(omega^2)."""
        return 0.5 * np.mean(omega**2) * self.L**2


def run_ns2d(config: RCDConfig, registry: RunRegistry) -> dict:
    """Run 2D Navier-Stokes simulation.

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
    params = NS2DParams(**config.model.params)
    solver = NS2DVorticitySolver(params, seed=config.run.seed)

    logger.info(f"Running NS2D: N={params.N}, nu={params.nu}")

    # Generate initial condition
    omega0 = solver.get_initial_condition()

    # Run baseline
    logger.info("Running baseline trajectory...")
    t, omega_baseline = solver.integrate(
        omega0,
        config.time.t0,
        config.time.t1,
        config.time.dt,
        config.time.save_stride,
    )

    # Apply perturbation
    inject_idx = get_injection_index(t, config.perturbation.t_inject)
    logger.info(f"Perturbation at t={t[inject_idx]:.3f} (index {inject_idx})")

    if config.perturbation.enabled:
        omega_at_inject = omega_baseline[inject_idx].copy()
        omega_perturbed = apply_perturbation(
            omega_at_inject,
            config.perturbation,
            solver.rng,
            L=solver.L,
        )

        logger.info("Running perturbed trajectory...")
        t_pert, omega_pert_trajectory = solver.integrate(
            omega_perturbed,
            t[inject_idx],
            config.time.t1,
            config.time.dt,
            config.time.save_stride,
        )

        omega_pert = np.zeros_like(omega_baseline)
        omega_pert[: inject_idx + 1] = omega_baseline[: inject_idx + 1]
        omega_pert[inject_idx:] = omega_pert_trajectory[
            : len(omega_baseline) - inject_idx
        ]
    else:
        omega_pert = omega_baseline.copy()

    # Save arrays
    save_arrays(
        registry.get_array_path(),
        t=t,
        omega_baseline=omega_baseline,
        omega_pert=omega_pert,
    )

    # Compute metrics
    logger.info("Computing metrics...")

    # Compute energy and enstrophy time series
    energy_baseline = np.array(
        [solver.compute_energy(omega_baseline[i]) for i in range(len(t))]
    )
    energy_pert = np.array(
        [solver.compute_energy(omega_pert[i]) for i in range(len(t))]
    )
    enstrophy_baseline = np.array(
        [solver.compute_enstrophy(omega_baseline[i]) for i in range(len(t))]
    )

    metrics = compute_all_metrics(
        omega_baseline,
        omega_pert,
        t,
        inject_idx,
        config.metrics,
        nu=params.nu,
        dx=solver.dx,
    )
    metrics["inject_idx"] = inject_idx
    metrics["inject_time"] = float(t[inject_idx])
    metrics["energy_baseline"] = energy_baseline.tolist()
    metrics["energy_pert"] = energy_pert.tolist()
    metrics["enstrophy"] = enstrophy_baseline.tolist()

    # Generate figure
    logger.info("Generating figures...")
    arrays = {"t": t, "u_baseline": omega_baseline, "u_pert": omega_pert}
    plot_recoverability_curves(
        arrays, metrics, registry.get_figure_path("recoverability_curves")
    )

    return metrics
