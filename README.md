# Reactor Point Kinetics & Transient Analysis

[![CI](https://github.com/Arashsyberbrother/reactor-point-kinetics-transient-analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/Arashsyberbrother/reactor-point-kinetics-transient-analysis/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Solves the stiff 7-ODE Point Reactor Kinetics Equations (PRKE) with six $^{235}\text{U}$ delayed-neutron precursor groups (Keepin, 1965; $\Lambda = 5.0\times 10^{-5}\text{ s}$, $\beta = 0.006502$) using custom fixed-step implicit solvers (Backward Euler, Crank–Nicolson, BDF2). Verified against the exact analytical Inhour solution and SciPy's adaptive Radau IIA solver across reactivity steps, scram shutdowns, linear ramps, and prompt-critical transients.

## Key Results (Convergence Study at $\Delta t = 2.5\times 10^{-4}\text{ s}$)

![Convergence Study](results/figures/fig7_convergence_study.png)

| Solver | Observed Order ($L_2$) | Theoretical Order | $L_2$ Error ($\Delta t = 2.5\times 10^{-4}\text{ s}$) | $L_\infty$ Error |
| :--- | :---: | :---: | :---: | :---: |
| **Backward Euler** | `0.988` | `1` | $1.047 \times 10^{-4}$ | $5.885 \times 10^{-4}$ |
| **Crank–Nicolson** | `2.000` | `2` | $5.170 \times 10^{-7}$ | $2.916 \times 10^{-6}$ |
| **BDF2** | `1.941` | `2` | $5.104 \times 10^{-6}$ | $6.133 \times 10^{-5}$ |

Full tables and figures for all 8 experiments are in [`results/tables/`](results/tables/) and [`results/figures/`](results/figures/).

## Setup & Usage

```bash
git clone https://github.com/Arashsyberbrother/reactor-point-kinetics-transient-analysis.git
cd reactor-point-kinetics-transient-analysis
pip install -r requirements.txt
pip install -e .
```

Run tests and experiments:

```bash
# Run test suite (55 tests)
pytest

# Run all 8 experiments and regenerate figures/tables
python scripts/run_all_experiments.py
```

## Documentation

- [PRKE derivation, Inhour equation & Prompt Jump Approximation](docs/theory.md)
- [Stiffness analysis & implicit solver stability](docs/numerical_methods.md)
- [Verification benchmarks & ringing analysis](docs/verification_benchmarks.md)

## Limitations & Notes

- **Point-kinetics assumption:** Assumes the spatial and energy flux shape $\psi(\mathbf{r}, E)$ remains constant during a transient, which breaks down during localized control-rod perturbations in large cores.
- **No thermal-hydraulic feedback:** Reactivity $\rho(t)$ is prescribed as a function of time; Doppler and moderator temperature feedback are not coupled.
- **Stiff ringing in Crank–Nicolson:** Because Crank–Nicolson is A-stable but not L-stable ($|R(-\infty)| = 1$), large timesteps ($\Delta t \gg \Lambda / \beta$) across abrupt reactivity steps produce high-frequency oscillations.

## License

MIT — see [LICENSE](LICENSE).
