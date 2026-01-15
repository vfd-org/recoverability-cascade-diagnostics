"""Formal mathematical definitions for recoverability diagnostics.

This module contains the explicit mathematical definitions used throughout
the RCD framework. These definitions are operational diagnostics, not proof
criteria. They mirror the symbolic forms in the accompanying paper.

=============================================================================
CORE DEFINITIONS
=============================================================================

1. DIVERGENCE METRIC
--------------------
Given a baseline trajectory u(t) and a perturbed trajectory u_ε(t), the
divergence in Sobolev norm H^s is:

    D_s(t) := ||u(t) - u_ε(t)||_{H^s}

where H^s is the Sobolev space of order s. In practice:
- s = 0 corresponds to L^2 norm
- s = 1 corresponds to H^1 norm (includes gradient)

For discrete implementations:
    D_0(t) = sqrt( sum_i |u_i(t) - u_ε_i(t)|^2 * dx )

For complex-valued fields (shell models):
    D_0(t) = sqrt( sum_n |u_n(t) - u_ε_n(t)|^2 )


2. RECOVERABILITY SCORE
-----------------------
The recoverability score quantifies the minimum relative divergence after
perturbation injection:

    R_s := inf_{t >= t_inj} D_s(t) / D_s(t_inj)

Interpretation:
- R_s < 1  : Perturbation partially recovers (damping dominates)
- R_s = 1  : Perturbation neither grows nor decays (marginal)
- R_s > 1  : Perturbation amplifies (but may remain bounded)

This is an OPERATIONAL diagnostic. R_s < 1 does not prove stability;
R_s > 1 does not prove blow-up.


3. RETURN TIME
--------------
The return time is the first time after injection when divergence falls
below a fraction α of its initial value:

    τ_return := inf{ t > t_inj : D_s(t) <= α * D_s(t_inj) }

Default tolerance: α = 0.1 (90% recovery)

If no such time exists within the integration window:
    τ_return = None (or ∞)


4. GROWTH FACTOR
----------------
The growth factor captures maximum amplification:

    G := sup_{t >= t_inj} D_s(t) / D_s(t_inj)

This quantifies worst-case perturbation growth. For dissipative systems
without forcing, G <= 1 is expected. For forced or unstable systems,
G > 1 indicates transient or sustained amplification.


=============================================================================
AUDITED ASSUMPTION
=============================================================================

The central assumption tested by this framework:

    ASSUMPTION (Local-to-Global Recoverability):
    Small perturbations to smooth solutions remain controlled for all
    future times under the same forcing and boundary conditions.

This assumption is IMPLICIT in standard continuation arguments. The RCD
framework exposes cases where this assumption may fail to be certifiable
from local bounds alone.

The diagnostic does NOT prove or disprove the assumption — it quantifies
the gap between local control (energy bounds, dissipation estimates) and
global behavior (long-time trajectory divergence).


=============================================================================
CASCADE-COHERENCE DIAGNOSTICS (Shell Models)
=============================================================================

5. ENERGY FLUX (CASCADE PROXY)
------------------------------
For shell models with complex velocities u_n at wavenumber k_n:

    Π_n ~ Im( u_{n+1} * conj(u_n) * conj(u_{n-1}) ) * k_n

This is a simplified proxy for energy flux across shell n. The total
cascade flux is:

    Π_total(t) = sum_n |Π_n(t)|


6. PHASE COHERENCE (ALIGNMENT PROXY)
------------------------------------
Phase coherence measures alignment between neighboring shells:

    C(t) := sum_n w_n * cos(φ_n - φ_{n+1})

where φ_n = arg(u_n) and w_n are energy-based weights.

Interpretation:
- C ~ 1  : Phases are aligned (coherent cascade)
- C ~ 0  : Phases are uncorrelated (incoherent)
- C < 0  : Phases are anti-aligned


7. CASCADE-COHERENCE GAP
------------------------
A key diagnostic signature: when flux increases while coherence decreases,
the system exhibits "cascade outruns coherence" — perturbations may grow
even as phase structure degrades.

This is quantified by tracking:
    dΠ/dt > 0  AND  dC/dt < 0

simultaneously.


=============================================================================
NUMERICAL CONSIDERATIONS
=============================================================================

8. INSTABILITY DETECTION
------------------------
Numerical instability (NaN/Inf) is INFORMATIVE, not erroneous, when it
occurs at physically meaningful parameter regimes (e.g., low viscosity).

On detection:
- Integration terminates cleanly
- Termination reason is logged
- Partial results are preserved
- This is interpreted as: "cascade amplification exceeds numerical
  resolution at these parameters"


=============================================================================
WHAT THIS FRAMEWORK DOES AND DOES NOT DO
=============================================================================

DOES:
- Audit recoverability under perturbation
- Expose continuation certification gaps
- Quantify cascade-coherence dynamics
- Provide reproducible diagnostics

DOES NOT:
- Solve Navier-Stokes or any millennium problem
- Claim blow-up or global regularity
- Introduce new physics or mathematical structures
- Replace rigorous mathematical analysis

=============================================================================
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class DiagnosticResult:
    """Container for recoverability diagnostic results.

    Attributes
    ----------
    D_s : float
        Divergence at a specific time ||u - u_ε||_{H^s}
    R_s : float
        Recoverability score: inf_{t >= t_inj} D_s(t) / D_s(t_inj)
    tau_return : float or None
        Return time τ_return, or None if no recovery
    G : float
        Growth factor: sup_{t >= t_inj} D_s(t) / D_s(t_inj)
    """
    D_s: float
    R_s: float
    tau_return: Optional[float]
    G: float


@dataclass
class CascadeCoherenceResult:
    """Container for cascade-coherence diagnostic results.

    Attributes
    ----------
    flux_total : float
        Total energy flux (cascade proxy)
    coherence : float
        Phase coherence (alignment proxy)
    flux_increasing : bool
        Whether flux is increasing
    coherence_decreasing : bool
        Whether coherence is decreasing
    cascade_outruns_coherence : bool
        True if flux_increasing AND coherence_decreasing
    """
    flux_total: float
    coherence: float
    flux_increasing: bool
    coherence_decreasing: bool
    cascade_outruns_coherence: bool


@dataclass
class NumericalStatus:
    """Container for numerical stability status.

    Attributes
    ----------
    stable : bool
        Whether integration completed without numerical issues
    termination_reason : str
        Reason for termination ('completed', 'numerical_instability', etc.)
    termination_time : float or None
        Time at which instability was detected, if applicable
    message : str
        Human-readable explanation
    """
    stable: bool
    termination_reason: str
    termination_time: Optional[float]
    message: str


# Constants for default tolerances
DEFAULT_RECOVERY_TOLERANCE = 0.1  # α in τ_return definition
DEFAULT_SOBOLEV_ORDER = 0  # L^2 norm by default


def format_assumption_statement() -> str:
    """Return the formal assumption statement for documentation."""
    return """
ASSUMPTION (Local-to-Global Recoverability):
Small perturbations to smooth solutions remain controlled for all
future times under the same forcing and boundary conditions.

This assumption is tested operationally by the RCD framework.
The diagnostics quantify the gap between local control and global behavior,
but do not prove or disprove the assumption.
"""
