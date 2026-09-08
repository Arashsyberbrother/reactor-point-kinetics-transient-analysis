# Scientific Specification: Reactor Point Kinetics & Transient Analysis

**Project 3 of the Research-Oriented Computational Nuclear Engineering Portfolio**  
**Repository:** `reactor-point-kinetics-transient-analysis`  
**System:** 7-ODE Point Reactor Kinetics Equations (PRKE) with 6 Delayed-Neutron Groups  
**Baseline Fission System:** Thermal-Neutron Fission of $^{235}\text{U}$  

---

## 1. Physical Motivation & Portfolio Narrative

This project represents the third stage in an integrated computational nuclear engineering portfolio:

$$\begin{aligned}
\text{\textbf{Project 1:}} &\quad \text{PINN & Numerical Foundations (1D Heat Equation, Crank-Nicolson, Error Metrics)} \\
&\quad\quad \big\downarrow \\
\text{\textbf{Project 2:}} &\quad \text{Steady-State Spatial Reactor Physics (1D Neutron Diffusion, Finite Differences, Power Iteration)} \\
&\quad\quad \big\downarrow \\
\text{\textbf{Project 3:}} &\quad \text{Time-Dependent Reactor Physics (Point Kinetics, Delayed Neutrons, Stiff Integration)} \\
&\quad\quad \big\downarrow \\
\text{\textbf{Future:}} &\quad \text{Scientific Machine Learning Applied to Reactor Dynamics & Transient Physics}
\end{aligned}$$

Project 2 solved the spatial eigenvalue problem to determine the static core flux shape $\psi(\mathbf{r})$ and criticality eigenvalue $k_{\text{eff}}$. **Project 3 advances the portfolio into time-dependent dynamics**, modeling how the global neutron population and thermal power respond dynamically to control rod motions, scram events, and reactivity insertions over time scales ranging from milliseconds to hundreds of seconds.

---

## 2. Mathematical Formulation

### 2.1 Governing Equations

The 7-equation Point Reactor Kinetics Equations (PRKE) with six delayed-neutron precursor groups are formulated as:

$$\frac{dn(t)}{dt} = \frac{\rho(t) - \beta}{\Lambda} n(t) + \sum_{i=1}^{6} \lambda_i C_i(t) + S(t)$$

$$\frac{dC_i(t)}{dt} = \frac{\beta_i}{\Lambda} n(t) - \lambda_i C_i(t), \quad i = 1, 2, \dots, 6$$

where $\beta = \sum_{i=1}^6 \beta_i$ is the total effective delayed neutron fraction.

### 2.2 Normalized Power Formulation

Because reactor thermal power $P(t)$ is directly proportional to neutron density ($P(t) = \kappa \Sigma_f v n(t) V_{\text{core}}$), and the system is linear in the state variables for a prescribed external reactivity $\rho(t)$, the governing equations apply identically to normalized power $p(t) = P(t)/P(0)$:

$$\frac{dp(t)}{dt} = \frac{\rho(t) - \beta}{\Lambda} p(t) + \sum_{i=1}^{6} \lambda_i c_i(t) + s_p(t)$$

$$\frac{dc_i(t)}{dt} = \frac{\beta_i}{\Lambda} p(t) - \lambda_i c_i(t), \quad i = 1, 2, \dots, 6$$

where $c_i(t) = C_i(t)/n(0)$ is the power-normalized precursor concentration.

### 2.3 Vector-Matrix State-Space Form

Define the state vector $\mathbf{y}(t) \in \mathbb{R}^7$:

$$\mathbf{y}(t) = \begin{bmatrix} n(t) \\ C_1(t) \\ C_2(t) \\ \vdots \\ C_6(t) \end{bmatrix}$$

The system is cast into linear state-space form:

$$\frac{d\mathbf{y}(t)}{dt} = \mathbf{A}(t) \mathbf{y}(t) + \mathbf{s}(t)$$

with system Jacobian matrix $\mathbf{A}(t) \in \mathbb{R}^{7 \times 7}$:

$$\mathbf{A}(t) = \begin{bmatrix} 
\frac{\rho(t) - \beta}{\Lambda} & \lambda_1 & \lambda_2 & \lambda_3 & \lambda_4 & \lambda_5 & \lambda_6 \\
\frac{\beta_1}{\Lambda} & -\lambda_1 & 0 & 0 & 0 & 0 & 0 \\
\frac{\beta_2}{\Lambda} & 0 & -\lambda_2 & 0 & 0 & 0 & 0 \\
\frac{\beta_3}{\Lambda} & 0 & 0 & -\lambda_3 & 0 & 0 & 0 \\
\frac{\beta_4}{\Lambda} & 0 & 0 & 0 & -\lambda_4 & 0 & 0 \\
\frac{\beta_5}{\Lambda} & 0 & 0 & 0 & 0 & -\lambda_5 & 0 \\
\frac{\beta_6}{\Lambda} & 0 & 0 & 0 & 0 & 0 & -\lambda_6 
\end{bmatrix}$$

and source vector $\mathbf{s}(t) = [S(t), 0, 0, 0, 0, 0, 0]^T$.

---

## 3. Variable Definitions & SI Units

| Symbol | Definition | Canonical SI Units | Physical Interpretation |
| :--- | :--- | :--- | :--- |
| $t$ | Simulation time | $\text{s}$ | Evolution coordinate |
| $n(t)$ | Total neutron population | $\text{dimensionless}$ | Power-equivalent or total core neutrons |
| $C_i(t)$ | Precursor concentration of group $i$ | $\text{dimensionless}$ | Normalized precursor nuclei ($c_i = C_i/n_0$) |
| $\rho(t)$ | Dynamic reactivity: $(k_{\text{eff}}-1)/k_{\text{eff}}$ | $\text{dimensionless}\ (\Delta k/k)$ | Core multiplication deviation; $\$ = \rho/\beta$ |
| $\beta_i$ | Effective delayed neutron fraction of group $i$ | $\text{dimensionless}$ | Absolute fraction of total fission neutrons |
| $\beta$ | Total effective delayed fraction $\sum \beta_i$ | $\text{dimensionless}$ | Total delayed fraction ($0.006502$) |
| $\lambda_i$ | Decay constant of precursor group $i$ | $\text{s}^{-1}$ | Characteristic half-life $T_{1/2, i} = \frac{\ln 2}{\lambda_i}$ |
| $\Lambda$ | Prompt neutron generation time ($l / k_{\text{eff}}$) | $\text{s}$ | Average time between fission generations ($50\,\mu\text{s}$) |
| $S(t)$ | Extraneous neutron source rate | $\text{s}^{-1}$ | Inherent or startup neutron source |
| $\omega_j$ | System eigenvalues (Inhour roots) | $\text{s}^{-1}$ | Roots of the Inhour characteristic equation |
| $T$ | Stable asymptotic reactor period ($1 / \omega_0$) | $\text{s}$ | Asymptotic exponential e-folding time |

---

## 4. Authoritative Nuclear Engineering Reference Data

The project standardizes on **thermal-neutron fission of $^{235}\text{U}$** from:
- **Primary Source:** G. R. Keepin, *Physics of Nuclear Kinetics*, Addison-Wesley (1965), Table 4-1.
- **Cross-References:** J. J. Duderstadt and L. J. Hamilton, *Nuclear Reactor Analysis*, Wiley (1976), Table 2-2; J. R. Lamarsh and A. J. Baratta, *Introduction to Nuclear Engineering*, 3rd ed., Prentice Hall (2001), Table 7.1.

| Group $i$ | Half-Life $T_{1/2, i}\ [\text{s}]$ | Decay Constant $\lambda_i\ [\text{s}^{-1}]$ | Absolute Fraction $\beta_i$ | Relative Yield $a_i = \beta_i / \beta$ | Mean Life $\tau_i = 1/\lambda_i\ [\text{s}]$ |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 55.72 | 0.0124 | 0.000215 | 0.033067 | 80.65 |
| 2 | 22.72 | 0.0305 | 0.001424 | 0.219010 | 32.79 |
| 3 | 6.22 | 0.1110 | 0.001274 | 0.195940 | 9.01 |
| 4 | 2.30 | 0.3010 | 0.002568 | 0.394955 | 3.32 |
| 5 | 0.61 | 1.1400 | 0.000748 | 0.115042 | 0.88 |
| 6 | 0.23 | 3.0100 | 0.000273 | 0.041987 | 0.33 |
| **Sum** | — | — | **0.006502** | **1.000000** | — |

- **Prompt Neutron Generation Time:** $\Lambda = 5.0 \times 10^{-5}\text{ s}$ ($50\,\mu\text{s}$).
- **Harmonic Average Precursor Decay Constant:** $\bar{\lambda} = \left( \frac{1}{\beta} \sum_{i=1}^6 \frac{\beta_i}{\lambda_i} \right)^{-1} \approx 0.07671\text{ s}^{-1}$.

---

## 5. Physical Assumptions & Scope Boundaries

1. **Space-Energy Invariance:** The spatial flux distribution $\psi(\mathbf{r})$ and energy spectrum $\chi(E)$ are assumed static during the transient ($\phi(\mathbf{r}, E, t) = \psi(\mathbf{r}, E) n(t)$).
2. **Lumped Node Representation:** Core spatial flux tilting, control rod shadowing, and xenon spatial oscillations are neglected.
3. **Discrete 6-Group Precursors:** Precursors are classified into six discrete decay families following Keepin (1965).
4. **Zero-Power Kinetics (No Inherent Feedback):** Thermal-hydraulic reactivity feedbacks (fuel Doppler coefficient $\alpha_f$, coolant density coefficient $\alpha_m$) are held uncoupled ($\rho = \rho_{\text{external}}(t)$), defining a mathematically clean benchmark for time-integration methods.
5. **Prompt-Supercritical Physics ($\rho \ge \beta$):** At $\rho = +1.05\$$, the prompt excess is $\rho - \beta = 0.05\beta = 3.251 \times 10^{-4}\,\Delta k/k$. The prompt growth rate is $\omega_{\text{prompt}} \approx (\rho - \beta)/\Lambda \approx +6.502\text{ s}^{-1}$, corresponding to a characteristic prompt timescale $\tau_{\text{prompt}} \approx 154\text{ ms}$ (not microseconds).
