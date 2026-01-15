# Contributing

Thanks for your interest in contributing to Recoverability Cascade Diagnostics (RCD).

## Project posture

This repository is **diagnostic-only**. Contributions should preserve:

- no claims of blow-up / global regularity
- no new physics or nonstandard theory
- reproducibility (deterministic seeds, config archiving, run registry)

## How to contribute

1. Fork the repo and create a feature branch
2. Add tests for any new behavior
3. Keep outputs under `artifacts/` (do not commit large run outputs)
4. Run:
   - `pytest -v`
   - at least one demo config in `configs/demos/`

## Style

- Prefer small, readable modules over clever abstractions
- Use matplotlib (no seaborn)
- Avoid hard-coding colors or styles in plots
- Document any numerical/stability limitations

## Reporting issues

Please include:
- command used
- config file
- run id folder (or `results.json` + `meta.json`)
- OS + Python version
