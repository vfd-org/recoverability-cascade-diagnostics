# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

RCD (Recoverability Cascade Diagnostics) is a diagnostic toolkit for analyzing perturbation dynamics in nonlinear PDEs. It includes solvers for 1D Burgers, Sabra shell model, and 2D Navier-Stokes, plus metrics for recoverability, cascade, and coherence analysis.

## Build & Run Commands

```bash
# Install package
pip install -e .

# Install with dev dependencies
pip install -e ".[dev]"

# Run demos
python -m rcd demo --config configs/demos/burgers_quick.yaml
python -m rcd demo --config configs/demos/shell_quick.yaml
python -m rcd demo --config configs/demos/ns2d_quick.yaml

# Run parameter sweep
python -m rcd sweep --config configs/demos/sweep_shell.yaml

# Generate figures from latest run
python -m rcd figures

# Run tests
pytest tests/ -v

# Run single test file
pytest tests/test_burgers.py -v

# Run single test
pytest tests/test_burgers.py::test_solver_short_integration -v
```

## Architecture

```
rcd/
├── cli.py                 # CLI entry point (demo, sweep, figures commands)
├── registry/
│   ├── schema.py          # Pydantic config schemas (RCDConfig, model params)
│   └── run_registry.py    # Run tracking, config archiving, reproducibility
├── solvers/
│   ├── burgers1d.py       # 1D Burgers pseudo-spectral solver (RK4)
│   ├── shell_sabra.py     # Sabra shell model solver (complex, RK4)
│   └── ns2d_vorticity.py  # 2D NS vorticity-streamfunction solver
├── perturbations/
│   └── protocols.py       # Perturbation injection (noise, spectral, bump)
├── metrics/
│   ├── recoverability.py  # Divergence, R_min, return time, energy
│   ├── cascade.py         # Shell energy, flux, intermittency
│   └── coherence.py       # Phase alignment, complex correlation
├── viz/
│   ├── fig_recoverability_curves.py
│   ├── fig_cascade_vs_coherence.py
│   └── fig_phase_map.py
├── experiments/
│   └── run_sweep.py       # Parameter sweep runner
└── utils/
    ├── logging.py         # Simple timestamped logger
    └── io.py              # npz/JSON save/load utilities
```

## Key Patterns

- **Config-driven**: All runs use YAML configs validated by Pydantic schemas
- **Reproducibility**: Single seed controls all RNG; every run archives config/meta
- **Artifacts**: Outputs go to `artifacts/runs/<run_id>/` with arrays.npz, results.json
- **Complex arrays**: Shell model uses complex numpy arrays; np.savez handles them correctly
- **Spectral methods**: Burgers and NS2D use pseudo-spectral with 2/3 dealiasing rule
- **RK4 integration**: All solvers use explicit RK4 time stepping

## Critical Constraints

- **No blow-up claims**: This is diagnostics only, not proof of regularity or blow-up
- **Matplotlib only**: No seaborn; use default plot styling
- **Save stride**: Store every `save_stride` steps to keep files small
- **Deterministic**: All randomness from config seed; no hidden RNG
