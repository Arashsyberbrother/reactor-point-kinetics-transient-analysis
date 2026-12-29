# Reactor Point Kinetics & Transient Analysis

[![CI](https://github.com/Arashsyberbrother/reactor-point-kinetics-transient-analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/Arashsyberbrother/reactor-point-kinetics-transient-analysis/actions/workflows/ci.yml)
[![Python Version](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Verification: Exact Analytical Inhour](https://img.shields.io/badge/verification-exact%20analytical%20inhour-success.svg)](docs/verification_benchmarks.md)

**Project 3 of the Research-Oriented Computational Nuclear Engineering Portfolio**

---

## 1. Executive Summary & Portfolio Narrative

This repository implements a mathematically rigorous, reproducible computational simulation laboratory for the **Point Reactor Kinetics Equations (PRKE)** with six delayed-neutron precursor groups. It models the time-dependent neutron population and thermal power evolution of a nuclear reactor core under control rod insertions, scram shutdowns, and reactivity accidents.

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│              COMPUTATIONAL NUCLEAR ENGINEERING PORTFOLIO TIMELINE               │
└─────────────────────────────────────────────────────────────────────────────────┘
  Project 1: Physics-Informed Neural Networks (PINN) & Numerical Foundations
             └─ 1D heat equation, Crank-Nicolson, analytical error analysis
                                       │
                                       ▼
  Project 2: Steady-State Reactor Physics & Spatial Neutronics
             └─ 1D 1-group neutron diffusion, finite-difference method,
                critical core thickness, flux shape, power iteration
                                       │
                                       ▼
  Project 3: Time-Dependent Reactor Dynamics & Stiff Kinetics (Current)
             └─ 7-ODE PRKE, 6-group delayed precursors, Keepin U-235 data,
                stiff implicit solvers (BDF2, CN, Euler), exact Inhour benchmark,
                Prompt Jump Approximation asymptotic theory
                                       │
                                       ▼
  Future:    Scientific Machine Learning for Reactor Dynamics & Transients
             └─ Neural ODEs / operator learning for coupled neutronic-thermal kinetics
```

Where Project 2 determined the static spatial core flux distribution $\psi(\mathbf{r})$ and criticality eigenvalue $k_{\text{eff}}$, **Project 3 advances the portfolio into time-dependent kinetics**, simulating core transient behavior across time scales spanning five orders of magnitude ($10^{-5}\text{ s}$ prompt generation time to $\approx 81\text{ s}$ precursor mean lifetime; Group 1 half-life $T_{1/2, 1} \approx 55.72\text{ s}$, mean lifetime $\tau_1 \approx 80.65\text{ s}$).

---

## 2. Core Physical & Mathematical Formulation

### 2.1 The 7-ODE PRKE System

Derived from the time-dependent Boltzmann neutron transport equation via Henry's adjoint-weighted space-time factorization ($\Phi(\mathbf{r}, E, t) = \psi(\mathbf{r}, E) n(t)$), the normalized point kinetics system is formulated as 7 coupled ordinary differential equations:

$$\frac{dn(t)}{dt} = \frac{\rho(t) - \beta}{\Lambda} n(t) + \sum_{i=1}^6 \lambda_i C_i(t) + S(t)$$

$$\frac{dC_i(t)}{dt} = \frac{\beta_i}{\Lambda} n(t) - \lambda_i C_i(t), \quad i = 1, 2, \dots, 6$$

where:
- $n(t)$ is the total core neutron population (or power fraction $p(t) = P(t)/P_0$).
- $C_i(t)$ is the delayed-neutron precursor concentration of group $i$.
- $\rho(t) = \frac{k_{\text{eff}}(t) - 1}{k_{\text{eff}}(t)}$ is the core dynamic reactivity.
- $\beta_i$ is the effective delayed neutron fraction for group $i$, with total fraction $\beta = \sum_{i=1}^6 \beta_i$.
- $\lambda_i$ is the radioactive decay constant for group $i$ ($T_{1/2, i} = \ln 2 / \lambda_i$).
- $\Lambda = l / k_{\text{eff}}$ is the prompt neutron generation time.
- $S(t)$ is an extraneous startup/intrinsic neutron source rate.

### 2.2 Authoritative Reference Data: Thermal Fission of $^{235}\text{U}$

All parameters standardize strictly on the foundational 6-group thermal fission data from **G. R. Keepin (1965)**, *Physics of Nuclear Kinetics*, Table 4-1:

$$\Lambda = 5.0 \times 10^{-5}\text{ s} \quad (50\,\mu\text{s}), \quad \beta = \sum_{i=1}^6 \beta_i = 0.006502$$

| Group $i$ | Half-Life $T_{1/2, i}\ [\text{s}]$ | Decay Constant $\lambda_i\ [\text{s}^{-1}]$ | Fraction $\beta_i$ | Relative Yield $a_i$ | Mean Lifetime $\tau_i = 1/\lambda_i\ [\text{s}]$ |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 55.72 | 0.0124 | 0.000215 | 0.033067 | 80.65 |
| 2 | 22.72 | 0.0305 | 0.001424 | 0.219010 | 32.79 |
| 3 | 6.22 | 0.1110 | 0.001274 | 0.195940 | 9.01 |
| 4 | 2.30 | 0.3010 | 0.002568 | 0.394955 | 3.32 |
| 5 | 0.61 | 1.1400 | 0.000748 | 0.115042 | 0.88 |
| 6 | 0.23 | 3.0100 | 0.000273 | 0.041987 | 0.33 |

---

## 3. Numerical Methods & Stiffness Analysis

### 3.1 Stiffness Analysis & Eigenvalue Characterization

The PRKE system in vector state-space form is:

$$\frac{d\mathbf{y}}{dt} = \mathbf{A}(t) \mathbf{y} + \mathbf{s}(t), \quad \mathbf{y} = [n, C_1, \dots, C_6]^T \in \mathbb{R}^7$$

The Jacobian $\mathbf{A}(t)$ possesses an arrow (bordered diagonal) structure. For constant reactivity, the PRKE Jacobian is autonomous and its seven eigenvalues coincide with the seven real roots of the Inhour equation. For time-dependent reactivity $\rho(t)$, the system is non-autonomous; a single global Inhour spectrum does not apply, though the Jacobian spectrum may be interpreted instantaneously (local-in-time):
- The stiff prompt eigenvalue is $\omega_6 \approx \frac{\rho - \beta}{\Lambda} \approx -130\text{ s}^{-1}$ at critical steady-state.
- The slowest precursor decay mode is $-\lambda_1 = -0.0124\text{ s}^{-1}$ (precursor mean lifetime $\tau_1 = 1/\lambda_1 \approx 80.65\text{ s}$, half-life $T_{1/2, 1} \approx 55.72\text{ s}$).

> [!NOTE]
> **Stiffness Ratio Rigor:** At the critical steady state ($\rho = 0$), the dominant eigenvalue is $\omega_0 = 0$. Consequently, the naive stiffness ratio $\max |\text{Re}(\omega)| / \min |\text{Re}(\omega)|$ is **mathematically undefined**. Instead, stiffness is governed by the ratio between the prompt mode and the slowest decay mode: $\mathcal{S}_{\text{eff}} = |\omega_6| / |\lambda_1| \approx 130.08 / 0.0124 \approx 1.05 \times 10^4$.

### 3.2 Explicit Instability Barrier

An explicit Euler scheme requires $\Delta t \le 2 / |\omega_6| \approx 2\Lambda / \beta \approx 15.4\,\mu\text{s}$. Integrating a 1000-second transient explicitly would demand over 65 million steps. Implicit A-stable methods bypass this stability boundary completely.

### 3.3 Custom Time-Integration Solvers

Three custom implicit fixed-step solvers and one high-accuracy adaptive reference solver were developed from first principles:

1. **Implicit (Backward) Euler:**
   - First-order: $\mathcal{O}(\Delta t)$.
   - A-stable and L-stable ($R(\infty) = 0$).
   - Linear step: $(\mathbf{I} - \Delta t \mathbf{A}_{k+1}) \mathbf{y}_{k+1} = \mathbf{y}_k + \Delta t \mathbf{s}_{k+1}$.
   - Strongly dissipative; monotonically damps prompt modes.

2. **Crank-Nicolson (Trapezoidal Rule):**
   - Second-order: $\mathcal{O}(\Delta t^2)$.
   - A-stable, but **strictly NOT L-stable** ($\lim_{z \to -\infty} |R(z)| = 1$).
   - Linear step: $\left(\mathbf{I} - \frac{\Delta t}{2}\mathbf{A}_{k+1}\right)\mathbf{y}_{k+1} = \left(\mathbf{I} + \frac{\Delta t}{2}\mathbf{A}_k\right)\mathbf{y}_k + \frac{\Delta t}{2}(\mathbf{s}_{k+1}+\mathbf{s}_k)$.
   - **Stiff Ringing:** When $\Delta t \gg \tau_{\text{prompt}}$, $R(\Delta t \omega_6) \approx -1$, causing spurious high-frequency numerical oscillations across rapid step insertions.

3. **BDF2 (Backward Differentiation Formula 2):**
   - Second-order: $\mathcal{O}(\Delta t^2)$.
   - A-stable for linear autonomous systems (stability angle $\alpha = 90^\circ$).
   - **Classification Rigor:** Standard BDF2 is second-order and A-stable, but is **strictly NOT classified as L-stable** under nonlinear multi-step ODE theory. It provides strong high-frequency damping without Crank-Nicolson ringing.
   - Startup: Self-starting with a single Backward Euler step.
   - Linear step: $(3\mathbf{I} - 2\Delta t \mathbf{A}_{k+1}) \mathbf{y}_{k+1} = 4\mathbf{y}_k - \mathbf{y}_{k-1} + 2\Delta t \mathbf{s}_{k+1}$.

4. **SciPy Radau IIA (Reference Solver):**
   - 5th-order fully implicit Runge-Kutta, A-stable and L-stable.
   - Adaptive local error control ($\text{rtol} = 10^{-10}, \text{atol} = 10^{-12}$) with analytical Jacobian.
   - Designated as the **high-accuracy numerical reference solution** (not called "exact").

---

## 4. Exact Analytical Step Benchmark (Inhour Theory)

For constant-coefficient step reactivity insertions, the Inhour equation provides an exact closed-form benchmark via Cauchy residue modal expansion:

$$\rho(\omega) = \omega \left( \Lambda + \sum_{i=1}^6 \frac{\beta_i}{\omega + \lambda_i} \right) \implies n_{\text{exact}}(t) = n_0 \sum_{j=0}^6 A_j e^{\omega_j t}$$

where the residue amplitudes $A_j$ satisfy:

$$A_j = \frac{\Lambda + \sum_{i=1}^6 \frac{\beta_i}{\omega_j + \lambda_i}}{\Lambda + \sum_{i=1}^6 \frac{\beta_i \lambda_i}{(\omega_j + \lambda_i)^2}}, \quad \sum_{j=0}^6 A_j = 1.0$$

The 7 roots $\omega_j$ are solved to residual $|f(\omega)| < 10^{-14}$ and verified against the companion matrix eigenvalues (agreement $< 2.5 \times 10^{-13}$).

---

## 5. Experimental Results & Verification Suite

All 8 experiments were executed automatically; numerical outputs were saved to `results/tables/` and plotted to `results/figures/`.

### Benchmark Summary Table

| Experiment | Physics Regime | Key Numerical Result | Verification Metric / Code Agreement |
| :--- | :--- | :--- | :--- |
| **Exp 1** | Critical Null Transient ($1000\text{ s}$) | 20,000 steps without drift | Power drift $\le 3.95 \times 10^{-14}$; Precursor drift $\le 1.13 \times 10^{-13}$ |
| **Exp 2** | $+0.20\$$ Step Transient ($50\text{ s}$) | Asymptotic period $T = 36.92\text{ s}$ | Radau vs. Exact: $L_\infty = 5.63 \times 10^{-11}$; PJA error: $0.25\%$ |
| **Exp 3** | $-0.20\$$ Step Transient ($50\text{ s}$) | Asymptotic period $T = -113.51\text{ s}$ | Radau vs. Exact: $L_\infty = 2.47 \times 10^{-11}$; PJA error: $0.057\%$ |
| **Exp 4** | $-\$5.00$ Deep Reactor Scram ($200\text{ s}$) | Rapid prompt drop to asymptotic limit $1/6$ | Radau vs. Exact: $L_\infty = 3.87 \times 10^{-13}$; BDF2: $L_\infty = 8.62 \times 10^{-2}$ |
| **Exp 5** | Linear Ramp ($+0.05\$/\text{s}$ over $15\text{ s}$) | Power reaches $68.87\times$ at $t=15\text{ s}$ | BDF2 vs. Radau: $L_\infty = 2.00 \times 10^{-4}$ (rel error $< 0.0003\%$) |
| **Exp 6** | Prompt Supercritical ($+\$1.05$) | Timescale $\tau_{\text{prompt}} \approx 153.8\text{ ms}$ | BDF2 vs. Radau: $L_\infty = 4.11 \times 10^{-6}$ ($\Delta t = 50\,\mu\text{s}$) |
| **Exp 7** | Convergence Order Study | Euler: $0.983$, CN: $2.000$, BDF2: $1.976$ | Confirms theoretical 1st and 2nd order convergence |
| **Exp 8** | Kinetic Sensitivity Analysis | 1-group vs 6-group max error: $37.09\%$ | Proves physical necessity of 6-group delayed modeling |

---

### Key Visual Benchmarks

#### 1. Positive Step Insertion & Prompt Jump Dynamics
![Figure 2: Positive Step Reactivity Transient](results/figures/fig2_positive_step.png)
*Figure 2: Response to a $+0.20\$$ step insertion. Following reactivity insertion, the solution exhibits a rapid prompt response approaching the Prompt Jump Approximation in the small-$\Lambda$ asymptotic limit ($n(0^+)/n_0 = 1/(1-\$) = 1/(1-0.20) = 1.250$), followed by delayed precursor buildup on an asymptotic reactor period $T = 36.92\text{ s}$. Exact analytical Inhour solution coincides with Radau IIA reference ($L_\infty = 5.63 \times 10^{-11}$).*

#### 2. Deep Reactor Scram & Persistent Precursor Decay Tail
![Figure 4: Deep Reactor Scram Transient](results/figures/fig4_scram_transient.png)
*Figure 4: Response to a $-5.00\$$ scram. Power undergoes a rapid prompt drop within $6\text{ ms}$ ($5\tau_{\text{prompt}}$), approaching the asymptotic prompt-jump limit $n(0^+)/n_0 = 1 / (1 + 5) = 1/6 \approx 0.1667$ (actual ODE value $0.1672$ at $5\tau_p$), after which shutdown power is strictly controlled by precursor radioactive decay ($\lambda_1 = 0.0124\text{ s}^{-1}, T_{1/2} = 55.7\text{ s}$).*

#### 3. Numerical Convergence Verification
![Figure 7: Numerical Convergence Study](results/figures/fig7_convergence_study.png)
*Figure 7: Normalized $L_\infty$ and $L_2$ error norms versus timestep $\Delta t$ against the exact analytical benchmark. Slopes demonstrate exact 1st-order convergence for Backward Euler ($p = 0.983$) and 2nd-order convergence for Crank-Nicolson ($p = 2.000$) and BDF2 ($p = 1.976$).*

#### 4. Parameter Sensitivity & Fidelity Benchmark
![Figure 8: Sensitivity Analysis](results/figures/fig8_sensitivity_analysis.png)
*Figure 8: Sensitivity to prompt lifetime $\Lambda$ ($1\,\mu\text{s}$ to $500\,\mu\text{s}$) and evaluation of 6-group versus 1-group delayed neutron models. A collapsed 1-group model incurs a 37.09% transient error, demonstrating the necessity of 6-group fidelity.*

---

### Physics Clarification: Prompt-Supercritical Timescale (Exp 6)

For $\rho = +1.05\$$ with $\beta = 0.006502$ and $\Lambda = 50\,\mu\text{s}$:

$$\rho - \beta = 0.05 \beta = 3.251 \times 10^{-4}\,\Delta k/k$$

$$\omega_{\text{prompt}} = \frac{\rho - \beta}{\Lambda} \approx 6.502\text{ s}^{-1} \implies \tau_{\text{prompt}} = \frac{1}{\omega_{\text{prompt}}} \approx 0.1538\text{ s} = 153.8\text{ ms}$$

> [!IMPORTANT]
> **Terminology & Physics Accuracy:** This case is characterized as **"prompt-dominated exponential growth with a characteristic timescale of approximately 154 ms for the chosen 5% prompt-supercritical excess."** It is **not** a microsecond-scale excursion. Microsecond doubling occurs only under extreme prompt supercriticality ($\rho \gg 2\$$).

---

## 6. Physical Assumptions & Scope Boundaries

1. **Space-Energy Invariance:** Core spatial flux shape $\psi(\mathbf{r})$ and spectrum $\chi(E)$ are held fixed during the transient ($\phi(\mathbf{r}, E, t) = \psi(\mathbf{r}, E) n(t)$).
2. **Zero-Power Kinetics:** Thermal-hydraulic reactivity feedbacks (fuel Doppler resonance broadening, moderator temperature/void coefficients) are excluded ($\rho = \rho_{\text{ext}}(t)$).
3. **Verification vs. Validation:** This repository performs **rigorous mathematical verification** against exact closed-form solutions and high-accuracy numerical reference benchmarks. **No physical experimental plant validation is claimed.**

---

## 7. Installation & Reproducibility

### Prerequisites
- Python 3.10 or higher
- Core dependencies: `numpy >= 1.24`, `scipy >= 1.10`, `matplotlib >= 3.7`, `pytest >= 7.3`

### Installation

```bash
# Clone the repository
git clone https://github.com/Arashsyberbrother/reactor-point-kinetics-transient-analysis.git
cd reactor-point-kinetics-transient-analysis

# Install dependencies
pip install -r requirements.txt
```

### Running the Automated Verification Suite

The repository contains 55 automated unit and physics verification tests:

```bash
pytest tests/ -v
```

### Running the Full Experiment Suite

Execute all 8 core experiments and regenerate all figures and benchmark CSV tables:

```bash
python scripts/run_all_experiments.py
```

All figures are written to `results/figures/` and all benchmark data tables are written to `results/tables/`.

---

## 8. Repository Structure

```
reactor-point-kinetics-transient-analysis/
├── pyproject.toml
├── requirements.txt
├── README.md
├── LICENSE
├── CITATION.cff
├── docs/
│   ├── scientific_specification.md    # Master engineering specification
│   ├── theory.md                      # Space-time derivation, Inhour, PJA, physics
│   ├── numerical_methods.md           # Stiffness, stability, BDF2, CN, Radau IIA
│   └── verification_benchmarks.md     # V&V report, benchmark tables, ringing proof
├── src/
│   └── prke/
│       ├── __init__.py
│       ├── constants.py               # Keepin (1965) U-235 thermal data
│       ├── models.py                  # 7-ODE PRKE system, Jacobian, reactivity
│       ├── inhour.py                  # Inhour root finder, residues, analytical benchmark
│       ├── spectrum.py                # Jacobian spectrum, timescales, stiffness
│       ├── metrics.py                 # Error norms, convergence orders, CSV exports
│       └── solvers/
│           ├── __init__.py
│           ├── base.py                # Abstract solver & Solution dataclass
│           ├── euler.py               # Implicit Backward Euler
│           ├── crank_nicolson.py      # Crank-Nicolson (trapezoidal)
│           ├── bdf2.py                # BDF2 (2nd-order multi-step)
│           └── reference.py           # SciPy Radau IIA adaptive reference
├── experiments/
│   ├── exp1_steady_state.py           # Exp 1: 1000s critical equilibrium
│   ├── exp2_positive_step.py          # Exp 2: +$0.20 step transient
│   ├── exp3_negative_step.py          # Exp 3: -$0.20 step transient
│   ├── exp4_scram_transient.py        # Exp 4: -$5.00 deep scram shutdown
│   ├── exp5_reactivity_ramp.py        # Exp 5: +$0.05/s linear ramp
│   ├── exp6_prompt_critical.py        # Exp 6: +$1.05 prompt supercritical
│   ├── convergence_study.py           # Exp 7: Systematic order of accuracy
│   └── sensitivity_analysis.py        # Exp 8: Lifetime & multi-group sensitivity
├── scripts/
│   └── run_all_experiments.py         # Master test & experiment runner
├── results/
│   ├── figures/                       # 8 publication-quality PNG figures
│   └── tables/                        # 8 verification benchmark CSV tables
└── tests/
    ├── test_constants.py              # Keepin data validation tests
    ├── test_models.py                 # 7-ODE RHS, equilibrium, Jacobian tests
    ├── test_inhour.py                 # Root interlacing, residues, exact benchmark
    ├── test_solvers.py                # Solver 1000s null transient, CN ringing tests
    └── test_convergence.py            # Automated order-of-accuracy tests
```

---

## 9. References

1. **Keepin, G. R.** (1965). *Physics of Nuclear Kinetics*. Addison-Wesley Publishing Company, Reading, MA.
2. **Duderstadt, J. J., & Hamilton, L. J.** (1976). *Nuclear Reactor Analysis*. John Wiley & Sons, New York.
3. **Hetrick, D. L.** (1971). *Dynamics of Nuclear Reactors*. University of Chicago Press, Chicago.
4. **Lamarsh, J. R., & Baratta, A. J.** (2001). *Introduction to Nuclear Engineering* (3rd ed.). Prentice Hall, Upper Saddle River, NJ.
5. **Hairer, E., & Wanner, G.** (1996). *Solving Ordinary Differential Equations II: Stiff and Differential-Algebraic Problems* (2nd ed.). Springer-Verlag, Berlin.
6. **Ascher, U. M., & Petzold, L. R.** (1998). *Computer Methods for Ordinary Differential Equations and Differential-Algebraic Equations*. SIAM, Philadelphia.

---

## 10. Citation

If you use this software or reference its benchmarks, please cite:

```bibtex
@software{reactor_point_kinetics_2026,
  author = {Mohammadrezaei, Arash},
  title = {Reactor Point Kinetics \& Transient Analysis},
  year = {2026},
  url = {https://github.com/Arashsyberbrother/reactor-point-kinetics-transient-analysis},
  version = {0.1.0}
}
```
