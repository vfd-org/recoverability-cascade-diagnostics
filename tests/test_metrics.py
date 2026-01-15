"""Tests for metrics computation on synthetic arrays."""

import numpy as np
import pytest

from rcd.metrics.recoverability import (
    compute_divergence_L2,
    compute_recoverability_score,
    compute_return_time,
    compute_energy,
)
from rcd.metrics.cascade import (
    compute_shell_energy,
    compute_total_energy,
    compute_energy_flux,
)
from rcd.metrics.coherence import (
    compute_phase_alignment,
    compute_complex_correlation,
)


class TestRecoverabilityMetrics:
    """Tests for recoverability metrics."""

    def test_divergence_L2_identical(self):
        """Identical trajectories have zero divergence."""
        u = np.random.randn(10, 64)
        D = compute_divergence_L2(u, u)
        np.testing.assert_array_almost_equal(D, 0)

    def test_divergence_L2_known(self):
        """Test divergence with known difference."""
        u1 = np.zeros((5, 100))
        u2 = np.ones((5, 100))
        D = compute_divergence_L2(u1, u2)
        expected = np.sqrt(100) * np.ones(5)  # ||1||_2 = sqrt(100)
        np.testing.assert_array_almost_equal(D, expected)

    def test_recoverability_score_recovery(self):
        """Test recoverability with recovering perturbation."""
        D = np.array([0, 0, 1.0, 0.8, 0.5, 0.3, 0.2])
        inject_idx = 2
        result = compute_recoverability_score(D, inject_idx)

        assert result["R_min"] == 0.2  # min after injection / D_inject
        assert result["D_inject"] == 1.0
        assert result["growth_factor"] == 1.0  # no growth above initial

    def test_recoverability_score_growth(self):
        """Test recoverability with growing perturbation."""
        D = np.array([0, 0, 1.0, 1.5, 2.0, 3.0, 2.5])
        inject_idx = 2
        result = compute_recoverability_score(D, inject_idx)

        assert result["R_min"] == 1.0  # min is D_inject itself
        assert result["growth_factor"] == 3.0  # max / D_inject

    def test_return_time_found(self):
        """Test return time when recovery occurs."""
        D = np.array([0, 0, 1.0, 0.8, 0.5, 0.05, 0.03])
        t = np.array([0, 1, 2, 3, 4, 5, 6])
        inject_idx = 2

        rt = compute_return_time(D, t, inject_idx, tol=0.1)
        assert rt == 3.0  # t[5] - t[2] = 5 - 2 = 3

    def test_return_time_not_found(self):
        """Test return time when no recovery."""
        D = np.array([0, 0, 1.0, 1.5, 2.0, 1.8, 1.5])
        t = np.array([0, 1, 2, 3, 4, 5, 6])
        inject_idx = 2

        rt = compute_return_time(D, t, inject_idx, tol=0.1)
        assert rt is None

    def test_energy_1d(self):
        """Test energy computation for 1D array."""
        u = np.ones(100)
        E = compute_energy(u)
        assert E == pytest.approx(50.0)  # 0.5 * 100 * 1^2

    def test_energy_2d(self):
        """Test energy computation for trajectory."""
        u = np.ones((5, 100))
        E = compute_energy(u)
        expected = 50.0 * np.ones(5)
        np.testing.assert_array_almost_equal(E, expected)


class TestCascadeMetrics:
    """Tests for cascade metrics."""

    def test_shell_energy(self):
        """Test shell energy computation."""
        u = np.array([1 + 0j, 0 + 1j, 2 + 0j])
        E = compute_shell_energy(u)
        expected = np.array([0.5, 0.5, 2.0])
        np.testing.assert_array_almost_equal(E, expected)

    def test_total_energy(self):
        """Test total energy."""
        u = np.array([1 + 0j, 0 + 1j, 2 + 0j])
        E_total = compute_total_energy(u)
        assert E_total == pytest.approx(3.0)

    def test_energy_flux_shape(self):
        """Test flux has correct shape."""
        u = np.random.randn(10, 16) + 1j * np.random.randn(10, 16)
        k_n = 2.0 ** np.arange(16)
        flux = compute_energy_flux(u, k_n, lambda_=2.0)
        assert flux.shape == (10, 16)


class TestCoherenceMetrics:
    """Tests for coherence metrics."""

    def test_phase_alignment_coherent(self):
        """Test phase alignment for perfectly aligned phases."""
        # All same phase
        u = np.exp(1j * 0.5) * np.ones(10)
        alignment = compute_phase_alignment(u)
        assert alignment == pytest.approx(1.0, abs=0.01)

    def test_complex_correlation(self):
        """Test complex correlation is non-negative."""
        u = np.random.randn(20, 10) + 1j * np.random.randn(20, 10)
        corr = compute_complex_correlation(u)
        assert (corr >= 0).all()
