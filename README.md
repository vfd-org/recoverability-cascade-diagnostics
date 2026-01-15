# Recoverability Cascade Diagnostics (RCD)

A reproducible diagnostic toolkit for **recoverability under perturbation** in nonlinear PDE models, with additional diagnostics for **cascade intensity** and **phase coherence** in turbulence proxies.

This repository is **diagnostic**: it does **not** claim blow-up, global regularity, or a solution to the Navier–Stokes millennium problem.

## What this is

- A reproducible computational framework for perturbation analysis
- Operational diagnostics for:
  - divergence growth under perturbations
  - recoverability scores and return times
  - transient amplification
  - cascade/coherence proxies (shell models)
- Parameter sweeps with archived configs and deterministic seeds

## What this is not

- A proof of blow-up or global regularity for any PDE
- A claim about or solution to the Navier–Stokes millennium problem
- A new physical theory or replacement for rigorous analysis

## Models included

- **1D viscous Burgers** (pseudo-spectral)
- **Sabra shell model** (turbulence proxy)
- **2D incompressible Navier–Stokes** (vorticity–streamfunction)

## Core diagnostics

Let u(t) be a baseline evolution and u^ε(t) be a perturbed evolution (perturbation injected at t_inj).

- **Divergence**:
  ```
  D_s(t) := ||u(t) - u^ε(t)||_{H^s}
  ```
- **Recoverability score**:
  ```
  R_s := inf_{t >= t_inj} D_s(t) / D_s(t_inj)
  ```
- **Return time** (threshold α ∈ (0,1)):
  ```
  τ_return := inf{t > t_inj : D_s(t) <= α D_s(t_inj)}
  ```
- **Growth factor**:
  ```
  G := sup_{t >= t_inj} D_s(t) / D_s(t_inj)
  ```

These quantities are **operational diagnostics** over finite windows, not proof criteria.

## Quickstart

### Install (editable)
```bash
pip install -e .
```

### Run demos
```bash
python -m rcd demo --config configs/demos/burgers_quick.yaml
python -m rcd demo --config configs/demos/shell_quick.yaml
python -m rcd demo --config configs/demos/ns2d_quick.yaml
```

### Run a parameter sweep
```bash
python -m rcd sweep --config configs/demos/sweep_shell.yaml
```

### Run tests
```bash
pytest -v
```

## Outputs & reproducibility

All runs are written to `artifacts/runs/<run_id>/` and include:

- `config_used.yaml` (exact config snapshot)
- `meta.json` (environment / timestamp)
- `results.json` (metrics summary + termination reason, if any)
- `arrays.npz` (saved arrays)

Figures are written to `artifacts/figures/`.

## Paper

An Overleaf-ready paper skeleton lives in:

```
paper/overleaf/
```

It is written to match the diagnostics produced here and makes no claims about blow-up or global regularity.

## Citation

If you use this toolkit, please cite the repository (see `CITATION.cff`).

## Contact

Lee Smart — Vibrational Field Dynamics Institute

- Email: contact@vibrationalfielddynamics.org
- X: @vfd_org

## License

MIT — see LICENSE.
