"""Smoke tests for Burgers 1D solver."""

import numpy as np
import pytest
from pathlib import Path
import tempfile

from rcd.registry.schema import RCDConfig, Burgers1DParams
from rcd.solvers.burgers1d import Burgers1DSolver, get_initial_condition
from numpy.random import default_rng


def test_initial_condition_sine_mix():
    """Test sine_mix initial condition generates valid array."""
    rng = default_rng(42)
    x = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    u0 = get_initial_condition(x, "sine_mix", rng)

    assert u0.shape == (64,)
    assert np.isfinite(u0).all()
    assert np.abs(u0).max() < 10  # Reasonable bounds


def test_initial_condition_gaussian():
    """Test gaussian initial condition."""
    rng = default_rng(42)
    x = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    u0 = get_initial_condition(x, "gaussian", rng)

    assert u0.shape == (64,)
    assert np.isfinite(u0).all()
    assert u0.min() >= 0  # Gaussian is non-negative


def test_solver_short_integration():
    """Test solver completes short integration with finite outputs."""
    params = Burgers1DParams(nx=64, L=2.0, nu=0.1, init_condition="sine_mix")
    solver = Burgers1DSolver(params, seed=42)

    u0 = get_initial_condition(solver.x, "sine_mix", solver.rng)
    t, u = solver.integrate(u0, 0.0, 0.1, dt=0.001, save_stride=10)

    assert t.shape[0] == u.shape[0]
    assert u.shape[1] == 64
    assert np.isfinite(u).all()
    assert np.isfinite(t).all()


def test_solver_energy_decreases():
    """Test that energy decreases for unforced Burgers."""
    params = Burgers1DParams(nx=128, L=2.0, nu=0.05, init_condition="sine_mix")
    solver = Burgers1DSolver(params, seed=42)

    u0 = get_initial_condition(solver.x, "sine_mix", solver.rng)
    t, u = solver.integrate(u0, 0.0, 1.0, dt=0.001, save_stride=100)

    # Compute energy at start and end
    E_start = 0.5 * np.sum(u[0] ** 2)
    E_end = 0.5 * np.sum(u[-1] ** 2)

    # Energy should decrease (dissipation)
    assert E_end < E_start


def test_solver_reproducibility():
    """Test that same seed gives same results."""
    params = Burgers1DParams(nx=64, L=2.0, nu=0.1, init_condition="sine_mix")

    solver1 = Burgers1DSolver(params, seed=123)
    u01 = get_initial_condition(solver1.x, "sine_mix", solver1.rng)
    _, u1 = solver1.integrate(u01, 0.0, 0.1, dt=0.001, save_stride=10)

    solver2 = Burgers1DSolver(params, seed=123)
    u02 = get_initial_condition(solver2.x, "sine_mix", solver2.rng)
    _, u2 = solver2.integrate(u02, 0.0, 0.1, dt=0.001, save_stride=10)

    np.testing.assert_array_almost_equal(u1, u2)
