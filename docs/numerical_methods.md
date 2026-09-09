# Numerical Methods: Stiff Integration of the PRKE

This document details the mathematical formulation, stability characteristics, algorithmic implementation, and stiffness considerations for integrating the 7-ODE Point Reactor Kinetics Equations.

---

## 1. Mathematical Structure & System Matrix

The PRKE system in state-space vector form is:

$$\frac{d\mathbf{y}(t)}{dt} = \mathbf{A}(t) \mathbf{y}(t) + \mathbf{s}(t)$$

where $\mathbf{y}(t) = [n(t), C_1(t), \dots, C_6(t)]^T \in \mathbb{R}^7$. The system Jacobian matrix $\mathbf{A}(t)$ exhibits a distinct **bordered diagonal (arrow) sparsity structure**:

$$\mathbf{A}(t) = \begin{bmatrix}
a_{00}(t) & \lambda_1 & \lambda_2 & \lambda_3 & \lambda_4 & \lambda_5 & \lambda_6 \\
\beta_1/\Lambda & -\lambda_1 & 0 & 0 & 0 & 0 & 0 \\
\beta_2/\Lambda & 0 & -\lambda_2 & 0 & 0 & 0 & 0 \\
\beta_3/\Lambda & 0 & 0 & -\lambda_3 & 0 & 0 & 0 \\
\beta_4/\Lambda & 0 & 0 & 0 & -\lambda_4 & 0 & 0 \\
\beta_5/\Lambda & 0 & 0 & 0 & 0 & -\lambda_5 & 0 \\
\beta_6/\Lambda & 0 & 0 & 0 & 0 & 0 & -\lambda_6
\end{bmatrix}$$

with $a_{00}(t) = \frac{\rho(t) - \beta}{\Lambda}$.

### 1.1 Structural Properties
- The submatrix $\mathbf{A}_{22} = \text{diag}(-\lambda_1, \dots, -\lambda_6)$ is diagonal and strictly negative-definite.
- Off-diagonal coupling occurs exclusively via the first row (precursor decay feeding neutron population) and the first column (fission production creating precursors).
- For $N=7$, direct dense linear solvers (via LU decomposition with partial pivoting) solve $(\mathbf{I} - \alpha \Delta t \mathbf{A})\mathbf{y} = \mathbf{b}$ in $< 1\,\mu\text{s}$ per step, eliminating the need for iterative linear solvers.

---

## 2. Stiffness Analysis & Eigenvalue Spectrum

### 2.1 The Classical Stiffness Problem in Reactor Kinetics

Stiffness in reactor kinetics arises from the vast disparity between:
1. **Prompt Neutron Dynamics:** Timescale $\tau_{\text{prompt}} = \frac{\Lambda}{\beta - \rho} \sim 10^{-5} - 10^{-2}\text{ s}$, governed by neutron lifetime $\Lambda \approx 50\,\mu\text{s}$.
2. **Delayed Precursor Dynamics:** Timescales $\tau_i = \frac{1}{\lambda_i} \approx 0.33 - 80.65\text{ s}$, governed by weak-force $\beta^-$ decay mean lifetimes (corresponding to half-lives $T_{1/2, i} \approx 0.23 - 55.72\text{ s}$).

### 2.2 Eigenvalue Spectrum Across Reactivity States

For constant reactivity $\rho$, the PRKE Jacobian $\mathbf{A}$ is autonomous and its seven eigenvalues coincide exactly with the roots of the Inhour equation:

$$\det(\omega \mathbf{I} - \mathbf{A}) = 0 \iff \rho = \omega \left( \Lambda + \sum_{i=1}^6 \frac{\beta_i}{\omega + \lambda_i} \right)$$

For time-dependent reactivity $\rho(t)$, the system is non-autonomous; a single global Inhour spectrum does not apply, though the Jacobian spectrum may be interpreted instantaneously (local-in-time).

For the baseline system ($\beta = 0.006502, \Lambda = 50\,\mu\text{s}$), the spectrum spans:

| Reactivity State $\rho$ | Dominant Eigenvalue $\omega_0\ [\text{s}^{-1}]$ | Prompt Eigenvalue $\omega_6\ [\text{s}^{-1}]$ | Slowest Decay $-\lambda_1\ [\text{s}^{-1}]$ | Spectral Spread $\Delta \omega$ |
| :--- | :---: | :---: | :---: | :---: |
| Critical ($\rho = 0.0\$$) | $0.0000$ | $-130.08$ | $-0.0124$ | $\sim 130\text{ s}^{-1}$ |
| Delayed Supercritical ($+0.20\$$) | $+0.0271$ | $-104.09$ | $-0.0124$ | $\sim 104\text{ s}^{-1}$ |
| Subcritical ($-0.20\$$) | $-0.0088$ | $-156.08$ | $-0.0124$ | $\sim 156\text{ s}^{-1}$ |
| Deep Scram ($-5.00\$$) | $-0.0123$ | $-780.20$ | $-0.0124$ | $\sim 780\text{ s}^{-1}$ |
| Prompt Supercritical ($+1.05\$$) | $+6.5020$ | $+6.5020$ (prompt mode) | $-0.0124$ | N/A (positive pole) |

### 2.3 Clarification on Stiffness Ratios

A standard definition of the stiffness ratio is:

$$\mathcal{S} = \frac{\max_j |\text{Re}(\omega_j)|}{\min_j |\text{Re}(\omega_j)|}$$

**Critical Rigor:** At the critical steady-state ($\rho = 0$), the dominant eigenvalue is identically zero: $\omega_0 = 0$. Consequently, the naive stiffness ratio $\mathcal{S} = \frac{130.08}{0} = \infty$ is **mathematically undefined**.

In this project, stiffness is characterized through:
- The effective dynamical stiffness ratio between the prompt mode and the slowest physical decay mode:
  $$\mathcal{S}_{\text{eff}} = \frac{|\omega_6|}{|\lambda_1|} \approx \frac{130.08}{0.0124} \approx 1.05 \times 10^4$$
- The severe stability restriction imposed on explicit numerical schemes.

### 2.4 Explicit Instability Barrier

An explicit Euler discretization $y_{k+1} = (1 + \Delta t \omega_6) y_k$ requires $|1 + \Delta t \omega_6| \le 1$ for linear numerical stability:

$$\Delta t \le \frac{2}{|\omega_6|} \approx \frac{2 \Lambda}{\beta} = \frac{2 \times 5.0 \times 10^{-5}}{0.006502} \approx 1.538 \times 10^{-5}\text{ s} \approx 15.4\,\mu\text{s}$$

Integrating a 1000-second transient with an explicit scheme would require $> 6.5 \times 10^7$ steps, accumulating floating-point roundoff and incurring prohibitive computational cost. Implicit, A-stable algorithms are therefore strictly necessary.

---

## 3. Custom Implicit Time-Integration Schemes

All custom solvers in this project are implemented with fixed timesteps $\Delta t$ using vector-matrix operations.

### 3.1 Implicit (Backward) Euler Solver

Backward Euler evaluates the RHS at the advanced time level $t_{k+1}$:

$$\frac{\mathbf{y}_{k+1} - \mathbf{y}_k}{\Delta t} = \mathbf{A}_{k+1} \mathbf{y}_{k+1} + \mathbf{s}_{k+1}$$

Rearranging into a linear system:

$$(\mathbf{I} - \Delta t \mathbf{A}_{k+1}) \mathbf{y}_{k+1} = \mathbf{y}_k + \Delta t \mathbf{s}_{k+1}$$

#### Stability & Damping Properties
- **Order of Accuracy:** First-order, $\mathcal{O}(\Delta t)$.
- **Stability Function:** $R(z) = \frac{1}{1 - z}$.
- **A-Stability:** $|R(z)| < 1$ for all $\text{Re}(z) < 0$.
- **L-Stability:** $\lim_{z \to -\infty} |R(z)| = 0$.
- **Behavior:** Strongly dissipative. Rapidly damps stiff prompt transients, but introduces significant numerical diffusion for larger timesteps.

---

### 3.2 Crank-Nicolson (Trapezoidal Rule) Solver

Crank-Nicolson averages the RHS between $t_k$ and $t_{k+1}$:

$$\frac{\mathbf{y}_{k+1} - \mathbf{y}_k}{\Delta t} = \frac{1}{2} \left( \mathbf{A}_{k+1} \mathbf{y}_{k+1} + \mathbf{s}_{k+1} + \mathbf{A}_k \mathbf{y}_k + \mathbf{s}_k \right)$$

Rearranging into a linear system:

$$\left( \mathbf{I} - \frac{\Delta t}{2} \mathbf{A}_{k+1} \right) \mathbf{y}_{k+1} = \left( \mathbf{I} + \frac{\Delta t}{2} \mathbf{A}_k \right) \mathbf{y}_k + \frac{\Delta t}{2} (\mathbf{s}_{k+1} + \mathbf{s}_k)$$

#### Stability & Ringing Phenomenon
- **Order of Accuracy:** Second-order, $\mathcal{O}(\Delta t^2)$.
- **Stability Function:** $R(z) = \frac{1 + z/2}{1 - z/2}$.
- **A-Stability:** $|R(z)| < 1$ for all $\text{Re}(z) < 0$.
- **L-Stability:** **Strictly NOT L-stable.** Because:
  $$\lim_{z \to -\infty} |R(z)| = \lim_{z \to -\infty} \left| \frac{1 + z/2}{1 - z/2} \right| = 1$$
- **Stiff Ringing:** When $\Delta t |\omega_6| \gg 1$, $R(\Delta t \omega_6) \approx -1$. Rather than decaying monotonically, the stiff prompt component oscillates with alternating signs between successive steps. Across sudden step reactivity insertions, this causes visible, unphysical numerical ringing unless $\Delta t \ll \tau_{\text{prompt}}$.

---

### 3.3 BDF2 (Second-Order Backward Differentiation Formula)

BDF2 approximates the derivative at $t_{k+1}$ using three time levels:

$$\frac{3 \mathbf{y}_{k+1} - 4 \mathbf{y}_k + \mathbf{y}_{k-1}}{2 \Delta t} = \mathbf{A}_{k+1} \mathbf{y}_{k+1} + \mathbf{s}_{k+1}$$

Rearranging into a linear system:

$$(3\mathbf{I} - 2\Delta t \mathbf{A}_{k+1}) \mathbf{y}_{k+1} = 4\mathbf{y}_k - \mathbf{y}_{k-1} + 2\Delta t \mathbf{s}_{k+1}$$

#### Algorithmic Startup
Because BDF2 is a two-step method requiring both $\mathbf{y}_k$ and $\mathbf{y}_{k-1}$, it cannot compute $\mathbf{y}_1$ directly from $\mathbf{y}_0$. A single first-order Backward Euler step is executed at $t = \Delta t$:

$$(\mathbf{I} - \Delta t \mathbf{A}_1) \mathbf{y}_1 = \mathbf{y}_0 + \Delta t \mathbf{s}_1$$

For $k \ge 1$, the standard 3-point BDF2 stencil is applied.

#### Stability & Classification
- **Order of Accuracy:** Second-order, $\mathcal{O}(\Delta t^2)$.
- **Stability Characteristic:** The roots of the characteristic polynomial $3\zeta^2 - 4\zeta + 1 - 2z\zeta^2 = 0$ satisfy $|\zeta| < 1$ for all $\text{Re}(z) \le 0$ (A-stable for linear autonomous systems).
- **L-Stability Rigor:** Standard BDF2 is **not** classified as L-stable under the strict Dahlquist definition (its stability angle is $\alpha = 90^\circ$ for linear autonomous scalar problems, but in non-linear multi-step ODE theory it is $A(\alpha)$-stable with $\alpha = 90^\circ$). At infinity, its roots satisfy $\zeta \to 0$, providing strong high-frequency damping without the unphysical ringing of Crank-Nicolson.

---

### 3.4 Future Second-Order L-Stable Alternative: TR-BDF2

For applications demanding both second-order accuracy and strict L-stability without multi-step startup complications, the **TR-BDF2** (Trapezoidal Backward Differentiation Formula 2) scheme serves as a premier candidate.

TR-BDF2 is a two-stage composite singly diagonally implicit Runge-Kutta (SDIRK) method:
1. **Stage 1 (Trapezoidal Rule):** Integrates from $t_k$ to $t_k + \gamma \Delta t$ (with optimal parameter $\gamma = 2 - \sqrt{2} \approx 0.5858$):
   $$\mathbf{y}_{k+\gamma} - \mathbf{y}_k = \frac{\gamma \Delta t}{2} \left[ \mathbf{f}(t_k, \mathbf{y}_k) + \mathbf{f}(t_{k+\gamma}, \mathbf{y}_{k+\gamma}) \right]$$
2. **Stage 2 (BDF2):** Integrates from $t_{k+\gamma}$ to $t_{k+1}$:
   $$\mathbf{y}_{k+1} - \frac{1}{\gamma(2-\gamma)} \mathbf{y}_{k+\gamma} + \frac{(1-\gamma)^2}{\gamma(2-\gamma)} \mathbf{y}_k = \frac{1-\gamma}{2-\gamma} \Delta t \, \mathbf{f}(t_{k+1}, \mathbf{y}_{k+1})$$

TR-BDF2 achieves $\mathcal{O}(\Delta t^2)$, is strictly A-stable and L-stable, eliminates all multi-step history storage, and prevents Crank-Nicolson ringing.

---

## 4. High-Accuracy Reference Solver: SciPy Radau IIA

To verify time-dependent transients without constant-reactivity restrictions, an adaptive reference solver is integrated using `scipy.integrate.solve_ivp`.

### 4.1 Specification
- **Method:** 5th-order Implicit Runge-Kutta of Radau IIA family (3 stages).
- **Stability:** Both A-stable and L-stable.
- **Jacobian:** Analytical Jacobian $\mathbf{A}(t)$ supplied directly to avoid finite-difference approximation errors.
- **Tolerances:** Relative tolerance $\text{rtol} = 10^{-10}$, absolute tolerance $\text{atol} = 10^{-12}$.
- **Terminology:** Designated strictly as the **"high-accuracy numerical reference solution"** (never called "exact").
