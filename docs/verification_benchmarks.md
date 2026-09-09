# Verification & Benchmark Report

This document reports the formal numerical verification and analytical benchmarking of the Point Reactor Kinetics Equations (PRKE) implementation.

---

## 1. Verification vs. Validation: Scientific Distinction

In computational nuclear engineering and ASME V&V standards, mathematical verification and physical validation are strictly separated:

- **Mathematical Verification ("Solving the equations right"):** Demonstrates that the numerical algorithms solve the underlying differential equations correctly and achieve their theoretical convergence rates, conservation properties, and stability limits.
- **Physical Validation ("Solving the right equations"):** Compares simulation results against experimental measurements from physical nuclear facilities (such as SPERT, TREAT, or commercial reactor plant telemetry).

> [!IMPORTANT]
> **Scientific Scope Declaration:** This project performs comprehensive **mathematical verification** against exact closed-form analytical solutions and high-accuracy numerical reference benchmarks. **No physical experimental validation is claimed.** Spatial flux variations, thermal-hydraulic reactivity feedbacks (Doppler, moderator density), and 3D transport effects are intentionally excluded to establish a rigorous, mathematically clean benchmark for stiff time-integration algorithms.

---

## 2. Exact Analytical Step Benchmark (Inhour Theory)

For constant-coefficient step reactivity insertions, the Inhour equation provides an exact, non-approximated analytical solution via Cauchy residue modal expansion:

$$n_{\text{exact}}(t) = n_0 \sum_{j=0}^6 A_j e^{\omega_j t}, \quad A_j = \frac{\Lambda + \sum_{i=1}^6 \frac{\beta_i}{\omega_j + \lambda_i}}{\Lambda + \sum_{i=1}^6 \frac{\beta_i \lambda_i}{(\omega_j + \lambda_i)^2}}$$

All 7 roots $\omega_j$ are calculated using bracketed Brent root-finding to within $|f(\omega)| < 10^{-14}$ and verified against the $7 \times 7$ Jacobian eigenvalues (maximum absolute discrepancy $< 2.5 \times 10^{-13}$).

The residue completeness identity $\sum_{j=0}^6 A_j = 1.0$ is verified to within machine precision ($|\sum A_j - 1.0| \le 1.11 \times 10^{-16}$).

---

## 3. Comprehensive Verification Benchmark Results

### Benchmark 1: Critical Null-Transient Preservation (Exp 1)
- **Configuration:** $\rho = 0.0\,\Delta k/k$, $S = 0$, $n(0) = 1.0$, $C_{i, 0} = \frac{\beta_i}{\Lambda \lambda_i} n_0$.
- **Integration Duration:** $t \in [0, 1000\text{ s}]$ ($10^3$ seconds of physical time).
- **Evaluation Criteria:** Maximum relative population drift $\max_t |n(t) - n_0|/n_0$ and precursor drift $\max_t \| \mathbf{C}(t) - \mathbf{C}_0 \|_\infty / \|\mathbf{C}_0\|_\infty$.

| Solver | Scheme Type | Timestep / Tolerance | Max Relative Power Drift | Max Relative Precursor Drift | Verification Status |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **Implicit Euler** | Custom Fixed-Step | $\Delta t = 0.05\text{ s}$ | $3.95 \times 10^{-14}$ | $1.13 \times 10^{-13}$ | **PASSED** |
| **Crank-Nicolson** | Custom Fixed-Step | $\Delta t = 0.05\text{ s}$ | $2.55 \times 10^{-15}$ | $7.39 \times 10^{-14}$ | **PASSED** |
| **BDF2** | Custom Fixed-Step | $\Delta t = 0.05\text{ s}$ | $1.78 \times 10^{-15}$ | $4.18 \times 10^{-14}$ | **PASSED** |
| **Radau IIA** | Adaptive Reference | $\text{rtol}=10^{-10}, \text{atol}=10^{-12}$ | $1.33 \times 10^{-15}$ | $1.50 \times 10^{-15}$ | **PASSED** |

*Conclusion:* All four solvers preserve the critical steady state to near floating-point precision over $1000\text{ s}$ ($20,000$ fixed timesteps), verifying exact algebraic equilibrium and null-space preservation.

---

### Benchmark 2: Positive Step Reactivity Insertion (Exp 2)
- **Configuration:** $\rho = +0.20\$$ ($+1.3004 \times 10^{-3}\,\Delta k/k$), $t \in [0, 50\text{ s}]$.
- **Spectral Characteristics:** Dominant root $\omega_0 = +2.7088 \times 10^{-2}\text{ s}^{-1}$, stable reactor period $T = 36.92\text{ s}$. Prompt root $\omega_6 = -104.09\text{ s}^{-1}$, prompt timescale $\tau_{\text{prompt}} = 9.57\text{ ms}$.
- **Prompt Jump Approximation (PJA):** $n(0^+) = n_0 / (1 - \$) = 1.2500$.
- **Numerical Power at $5\tau_{\text{prompt}}$ ($t = 50\text{ ms}$):** $n(50\text{ ms}) = 1.2525$.
- **PJA Singular Perturbation Discrepancy:** $0.25\%$, confirming prompt jump asymptotic theory.
- **Reference Accuracy:** Radau IIA vs. Exact Analytical Benchmark: $L_\infty = 5.63 \times 10^{-11}$.
- **BDF2 Accuracy ($\Delta t = 1\text{ ms}$):** $L_\infty = 1.37 \times 10^{-3}$.

---

### Benchmark 3: Negative Step Reactivity Insertion (Exp 3)
- **Configuration:** $\rho = -0.20\$$ ($-1.3004 \times 10^{-3}\,\Delta k/k$), $t \in [0, 50\text{ s}]$.
- **Spectral Characteristics:** Dominant root $\omega_0 = -8.8102 \times 10^{-3}\text{ s}^{-1}$, stable period $T = -113.51\text{ s}$. Prompt root $\omega_6 = -156.08\text{ s}^{-1}$, prompt timescale $\tau_{\text{prompt}} = 6.39\text{ ms}$.
- **PJA Prompt Drop:** $n(0^+) = n_0 / (1 + |\$|) = 0.8333$ (-16.7%).
- **Numerical Power at $5\tau_{\text{prompt}}$ ($t = 30\text{ ms}$):** $n(30\text{ ms}) = 0.8339$.
- **PJA Discrepancy:** $0.057\%$.
- **Reference Accuracy:** Radau IIA vs. Exact Analytical Benchmark: $L_\infty = 2.47 \times 10^{-11}$.
- **BDF2 Accuracy ($\Delta t = 1\text{ ms}$):** $L_\infty = 1.81 \times 10^{-3}$.

---

### Benchmark 4: Deep Reactor Scram (Exp 4)
- **Configuration:** Instantaneous shutdown rod insertion $\rho = -5.00\$$ ($-3.251 \times 10^{-2}\,\Delta k/k$), $t \in [0, 200\text{ s}]$.
- **Spectral Characteristics:** Dominant eigenvalue $\omega_0 = -1.2315 \times 10^{-2}\text{ s}^{-1}$, asymptotic decay period $T = -81.20\text{ s}$.
- **Prompt Drop Physics:** $\tau_{\text{prompt}} = 1.28\text{ ms}$. PJA asymptotic prompt-jump limit: $n(0^+) = \frac{1}{1 + 5} n_0 = \frac{1}{6} \approx 0.1667$.
- **Numerical Power at $5\tau_{\text{prompt}}$ ($t = 6\text{ ms}$):** $n(6\text{ ms}) = 0.1672$, demonstrating the rapid prompt drop toward the asymptotic limit.
- **Precursor Tail:** Beyond $t > 1\text{ s}$, power decay rate is strictly governed by the slowest precursor group decay constant $\lambda_1 = 0.0124\text{ s}^{-1}$. Even a massive $-5\$$ insertion cannot force power to zero faster than precursor decay allows.
- **Reference Accuracy:** Radau IIA vs. Exact Analytical Benchmark over $200\text{ s}$: $L_\infty = 3.87 \times 10^{-13}$.

---

### Benchmark 5: Linear Reactivity Ramp (Exp 5)
- **Configuration:** Continuous control rod withdrawal $\rho(t) = \gamma t$ with $\gamma = +0.050\$/\text{s}$, $t \in [0, 15\text{ s}]$, reaching $+0.75\$$ at $t = 15\text{ s}$.
- **Non-Autonomous Dynamics:** Analytical Inhour solution does not apply; benchmarked code-to-code against the Radau IIA reference solver.
- **Power Response:** Power accelerates smoothly from $n_0 = 1.0$ to $n(15\text{ s}) = 68.8684$.
- **Code-to-Code Agreement ($\Delta t = 1\text{ ms}$):**
  - BDF2 vs. Radau IIA: $L_\infty = 2.00 \times 10^{-4}$ (rel error $< 0.0003\%$).
  - Crank-Nicolson vs. Radau IIA: $L_\infty = 2.26 \times 10^{-4}$.
  - Implicit Euler vs. Radau IIA: $L_\infty = 5.66 \times 10^{-2}$.

---

### Benchmark 6: Prompt-Supercritical Transient (Exp 6)
- **Configuration:** $\rho = +1.05\$$ ($+6.8271 \times 10^{-3}\,\Delta k/k$), $t \in [0, 50\text{ ms}]$, $\Delta t = 50\,\mu\text{s}$.
- **Physics Characterization:** Prompt-dominated exponential growth with a characteristic timescale of $\tau_{\text{prompt}} = \frac{\Lambda}{\rho - \beta} \approx 153.8\text{ ms}$ for the chosen 5% prompt-supercritical excess ($\omega_{\text{prompt}} \approx 6.502\text{ s}^{-1}$).
- **Power Growth:** Full 7-ODE solution at $t = 50\text{ ms}$ reaches $n(50\text{ ms}) = 9.2426$.
- **Code-to-Code Agreement:** BDF2 vs. Radau IIA: $L_\infty = 4.11 \times 10^{-6}$.

---

### Benchmark 7: Order-of-Accuracy Convergence Verification (Exp 7)

A step reactivity transient ($\rho = +0.10\$, t \in [0, 5\text{ s}]$) was solved over systematically refined timesteps $\Delta t \in \{4.0, 2.0, 1.0, 0.5, 0.25\}\text{ ms}$, measuring errors against the exact Inhour analytical benchmark.

The observed convergence rate $p$ is calculated from consecutive step doublings:

$$p = \frac{\ln(E_{2\Delta t} / E_{\Delta t})}{\ln 2}$$

| Solver | Timestep $\Delta t\ [\text{s}]$ | $L_\infty$ Normalized Error | $L_2$ Normalized Error | Observed Order $p$ ($L_\infty$) | Theoretical Order |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Backward Euler** | $0.00400$ | $7.9538 \times 10^{-3}$ | $1.4944 \times 10^{-3}$ | — | 1 |
| | $0.00200$ | $4.3275 \times 10^{-3}$ | $7.9175 \times 10^{-4}$ | **0.878** | 1 |
| | $0.00100$ | $2.2726 \times 10^{-3}$ | $4.0855 \times 10^{-4}$ | **0.929** | 1 |
| | $0.00050$ | $1.1631 \times 10^{-3}$ | $2.0769 \times 10^{-4}$ | **0.966** | 1 |
| | $0.00025$ | $5.8852 \times 10^{-4}$ | $1.0474 \times 10^{-4}$ | **0.983** | **1.0** |
| **Crank-Nicolson** | $0.00400$ | $7.6394 \times 10^{-4}$ | $1.3427 \times 10^{-4}$ | — | 2 |
| | $0.00200$ | $1.8742 \times 10^{-4}$ | $3.3185 \times 10^{-5}$ | **2.027** | 2 |
| | $0.00100$ | $4.6650 \times 10^{-5}$ | $8.2752 \times 10^{-6}$ | **2.006** | 2 |
| | $0.00050$ | $1.1668 \times 10^{-5}$ | $2.0680 \times 10^{-6}$ | **1.999** | 2 |
| | $0.00025$ | $2.9173 \times 10^{-6}$ | $5.1699 \times 10^{-7}$ | **2.000** | **2.0** |
| **BDF2** | $0.00400$ | $2.3168 \times 10^{-3}$ | $4.1818 \times 10^{-4}$ | — | 2 |
| | $0.00200$ | $6.4913 \times 10^{-4}$ | $1.1444 \times 10^{-4}$ | **1.836** | 2 |
| | $0.00100$ | $1.7317 \times 10^{-4}$ | $2.9994 \times 10^{-5}$ | **1.906** | 2 |
| | $0.00050$ | $4.4754 \times 10^{-5}$ | $7.6830 \times 10^{-6}$ | **1.952** | 2 |
| | $0.00025$ | $1.1378 \times 10^{-5}$ | $1.9427 \times 10^{-6}$ | **1.976** | **2.0** |

*Verification Summary:* Backward Euler converges asymptotically at rate $1.0$ (observed $0.983$), Crank-Nicolson converges exactly at rate $2.0$ (observed $2.000$), and BDF2 converges at rate $2.0$ (observed $1.976$).

---

## 4. Crank-Nicolson Stiff Ringing Demonstration

A celebrated phenomenon in stiff numerical integration is the vulnerability of Crank-Nicolson to **spurious high-frequency oscillations (ringing)** across rapid transients.

### Mathematical Root Cause
The stability rational function of Crank-Nicolson is:

$$R(z) = \frac{1 + z/2}{1 - z/2}$$

For prompt eigenvalues $\omega_6 \approx -130\text{ s}^{-1}$ and timesteps $\Delta t = 0.05\text{ s}$:

$$z = \Delta t \omega_6 \approx -6.5 \implies R(-6.5) = \frac{1 - 3.25}{1 + 3.25} = -\frac{2.25}{4.25} \approx -0.529$$

Because $R(z) < 0$, the prompt mode inverts sign at every single timestep, decaying slowly as $(-0.529)^k$ rather than decaying monotonically to zero.

### Numerical Evidence
When integrating a $+0.20\$$ step with $\Delta t = 0.05\text{ s}$:
- **Crank-Nicolson:** Shows alternating $\pm 1.5\%$ oscillations across the first 10 steps ($0.5\text{ s}$).
- **BDF2:** Damps the stiff mode monotonically within 2 timesteps due to its asymptotic decay property $\lim_{z \to -\infty} \zeta(z) = 0$.
- **Backward Euler:** Damps monotonically in 1 timestep ($R(-6.5) = 1/(1+6.5) = +0.133 > 0$).

This proves why BDF2 is practically superior to Crank-Nicolson for stiff kinetics transients involving abrupt rod motions.

---

## 5. Kinetic Parameter Sensitivity Analysis (Exp 8)

### 5.1 Sensitivity to Generation Time $\Lambda$
Varying $\Lambda$ from $1.0\,\mu\text{s}$ (fast reactor spectrum) to $500.0\,\mu\text{s}$ (heavy water/graphite spectrum) under a $+0.20\$$ step:
- The initial prompt jump timescale spans two orders of magnitude: $\tau_{\text{prompt}} = 1.92 \times 10^{-4}\text{ s}$ to $9.61 \times 10^{-2}\text{ s}$.
- Asymptotically ($t > 10\text{ s}$), all trajectories converge to identical growth rates because delayed neutron half-lives dominate long-term kinetics, rendering $\Lambda$ negligible in the delayed-supercritical asymptotic state.

### 5.2 6-Group vs. 1-Effective-Group Approximation
To verify why 6-group precursor modeling is essential:
- A collapsed 1-group model with $\bar{\lambda} = \left(\sum \beta_i/\lambda_i\right)^{-1} \approx 0.07671\text{ s}^{-1}$ was simulated under identical reactivity.
- **Maximum Transient Discrepancy:** The 1-group model produces an error of **$37.09\%$** at $t \approx 30\text{ s}$ during the delayed transient, because it fails to capture the short-lived precursor groups ($i=4, 5, 6$) that dominate initial transient buildup.
- This demonstrates conclusively that multi-group precursor kinetics is indispensable for reactor safety analysis.
