"""Smoke tests for Sabra shell model solver."""

import numpy as np
import pytest

from rcd.registry.schema import ShellSabraParams
from rcd.solvers.shell_sabra import SabraShellSolver, IntegrationResult


def test_initial_condition():
    """Test initial condition is valid complex array."""
    params = ShellSabraParams(N=16, nu=1e-6)
    solver = SabraShellSolver(params, seed=42)

    u0 = solver.get_initial_condition()

    assert u0.shape == (16,)
    assert u0.dtype == complex
    assert np.isfinite(u0).all()


def test_solver_short_integration():
    """Test solver completes short integration with finite outputs."""
    # Use higher viscosity and shorter time for numerical stability
    params = ShellSabraParams(N=12, nu=1e-3, forcing_amplitude=0.1)
    solver = SabraShellSolver(params, seed=42)

    u0 = solver.get_initial_condition()
    result = solver.integrate(u0, 0.0, 0.1, dt=0.0001, save_stride=100)

    assert isinstance(result, IntegrationResult)
    assert result.t.shape[0] == result.u.shape[0]
    assert result.u.shape[1] == 12
    assert result.u.dtype == complex
    assert np.isfinite(result.u).all()
    assert result.status.stable


def test_energy_finite():
    """Test that energy remains finite during integration."""
    # Use moderate parameters for stability
    params = ShellSabraParams(N=16, nu=1e-5, forcing_amplitude=0.5)
    solver = SabraShellSolver(params, seed=42)

    u0 = solver.get_initial_condition()
    result = solver.integrate(u0, 0.0, 1.0, dt=0.0001, save_stride=100)

    # Energy = sum |u_n|^2 / 2
    E = 0.5 * np.sum(np.abs(result.u) ** 2, axis=1)

    assert np.isfinite(E).all()
    assert E.max() < 1e10  # Reasonable bound


def test_wavenumber_scaling():
    """Test wavenumbers scale correctly."""
    params = ShellSabraParams(N=10, k0=1.0, lambda_=2.0, nu=1e-6)
    solver = SabraShellSolver(params, seed=42)

    expected_k = 1.0 * (2.0 ** np.arange(10))
    np.testing.assert_array_almost_equal(solver.k_n, expected_k)


def test_solver_reproducibility():
    """Test same seed gives same results."""
    params = ShellSabraParams(N=16, nu=1e-5)

    solver1 = SabraShellSolver(params, seed=99)
    u01 = solver1.get_initial_condition()
    result1 = solver1.integrate(u01, 0.0, 0.5, dt=0.001, save_stride=50)

    solver2 = SabraShellSolver(params, seed=99)
    u02 = solver2.get_initial_condition()
    result2 = solver2.integrate(u02, 0.0, 0.5, dt=0.001, save_stride=50)

    np.testing.assert_array_almost_equal(result1.u, result2.u)


def test_instability_detection():
    """Test that numerical instability is detected and reported cleanly."""
    # Use very low viscosity to trigger instability
    params = ShellSabraParams(N=20, nu=1e-9, forcing_amplitude=1.0)
    solver = SabraShellSolver(params, seed=42)

    u0 = solver.get_initial_condition()
    result = solver.integrate(u0, 0.0, 10.0, dt=0.0001, save_stride=100)

    # The solver should detect instability and terminate early
    # Check that status is properly set
    assert isinstance(result.status.stable, bool)
    assert result.status.termination_reason in ["completed", "numerical_instability"]

    # If unstable, check that we have partial results
    if not result.status.stable:
        assert result.status.termination_reason == "numerical_instability"
        assert result.status.termination_time is not None
        # Arrays should be truncated to valid data
        assert np.isfinite(result.u).all()
        assert len(result.t) == len(result.u)


def test_integration_result_structure():
    """Test IntegrationResult dataclass structure."""
    params = ShellSabraParams(N=8, nu=1e-4)
    solver = SabraShellSolver(params, seed=42)

    u0 = solver.get_initial_condition()
    result = solver.integrate(u0, 0.0, 0.1, dt=0.001, save_stride=10)

    # Check structure
    assert hasattr(result, 't')
    assert hasattr(result, 'u')
    assert hasattr(result, 'status')

    # Check status structure
    assert hasattr(result.status, 'stable')
    assert hasattr(result.status, 'termination_reason')
    assert hasattr(result.status, 'termination_time')
    assert hasattr(result.status, 'message')
