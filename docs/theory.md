# Physical & Mathematical Theory: Point Reactor Kinetics

This document presents the theoretical foundation of the Point Reactor Kinetics Equations (PRKE) with six delayed-neutron precursor groups for thermal-neutron fission of $^{235}\text{U}$.

---

## 1. Derivation from the Space-Energy-Time Neutron Transport Equation

The time-dependent neutron distribution in a nuclear reactor core is governed by the energy-dependent neutron transport equation or its diffusion approximation. In multigroup or continuous-energy diffusion theory:

$$\frac{1}{v(E)} \frac{\partial \Phi(\mathbf{r}, E, t)}{\partial t} = \nabla \cdot D(\mathbf{r}, E) \nabla \Phi(\mathbf{r}, E, t) - \Sigma_t(\mathbf{r}, E) \Phi(\mathbf{r}, E, t) + \int_0^\infty \Sigma_s(E' \to E) \Phi(\mathbf{r}, E', t) dE' + (1-\beta) \chi_p(E) \mathcal{F}[\Phi] + \sum_{i=1}^6 \lambda_i C_i(\mathbf{r}, t) \chi_{d, i}(E) + S_{\text{ext}}(\mathbf{r}, E, t)$$

$$\frac{\partial C_i(\mathbf{r}, t)}{\partial t} = \beta_i \mathcal{F}[\Phi] - \lambda_i C_i(\mathbf{r}, t), \quad i = 1, \dots, 6$$

where the fission production operator is:

$$\mathcal{F}[\Phi] = \int_0^\infty \nu(E') \Sigma_f(\mathbf{r}, E') \Phi(\mathbf{r}, E', t) dE'$$

### 1.1 The Space-Time Factorization Ansatz (Henry's Adjoint Formulation)

To isolate the global amplitude dynamics from spatial flux shape changes, the neutron flux is factored into:

$$\Phi(\mathbf{r}, E, t) = \psi(\mathbf{r}, E, t) \cdot n(t)$$

where $\psi(\mathbf{r}, E, t)$ is a normalized spatial-energy shape function and $n(t)$ is the time-dependent amplitude function (representing global core power).

To ensure a unique factorization, an adjoint weighting function $\psi^\dagger(\mathbf{r}, E)$—typically the static fundamental adjoint (neutron importance) flux from the unperturbed critical state—is introduced, imposing the time-invariant normalization:

$$\int_V d^3r \int_0^\infty dE \, \frac{\psi^\dagger(\mathbf{r}, E) \psi(\mathbf{r}, E, t)}{v(E)} = \text{constant}$$

### 1.2 Definition of Kinetic Parameters

Multiplying the governing equations by $\psi^\dagger(\mathbf{r}, E)$, integrating over all space and energy, and applying the normalization condition yields the classic Point Reactor Kinetics Equations:

$$\frac{dn(t)}{dt} = \frac{\rho(t) - \beta}{\Lambda} n(t) + \sum_{i=1}^6 \lambda_i C_i(t) + S(t)$$

$$\frac{dC_i(t)}{dt} = \frac{\beta_i}{\Lambda} n(t) - \lambda_i C_i(t), \quad i = 1, 2, \dots, 6$$

where the integral kinetic parameters are defined rigorously as:

- **Reactivity $\rho(t)$:**
  $$\rho(t) = \frac{1}{F(t)} \int_V d^3r \int_0^\infty dE \, \psi^\dagger \left[ \nabla \cdot D \nabla - \Sigma_t + \int \Sigma_s dE' + \chi \mathcal{F} \right] \psi$$
  where $F(t) = \int_V d^3r \int_0^\infty dE \, \psi^\dagger \chi \mathcal{F}[\psi]$ is the total core fission adjoint production.

- **Prompt Neutron Generation Time $\Lambda(t)$:**
  $$\Lambda(t) = \frac{1}{F(t)} \int_V d^3r \int_0^\infty dE \, \frac{\psi^\dagger(\mathbf{r}, E) \psi(\mathbf{r}, E, t)}{v(E)}$$
  In thermal reactors, $\Lambda \approx l / k_{\text{eff}} \approx 10^{-5} - 10^{-4}\text{ s}$, representing the mean time between the birth of a fission neutron and the initiation of a subsequent fission event.

- **Effective Delayed Neutron Fraction $\beta_i(t)$:**
  $$\beta_i(t) = \frac{1}{F(t)} \int_V d^3r \int_0^\infty dE \, \psi^\dagger(\mathbf{r}, E) \chi_{d, i}(E) \beta_i \mathcal{F}[\psi]$$
  Because delayed neutrons are born at lower kinetic energies ($\sim 400 - 500\text{ keV}$) than prompt neutrons ($\sim 2\text{ MeV}$), they experience less fast leakage in thermal reactors. Consequently, their importance $\psi^\dagger$ is higher, making $\beta_{\text{eff}} > \beta_{\text{physical}}$.

---

## 2. Delayed-Neutron Precursor Physics

### 2.1 Nuclear Origin of Delayed Neutrons

During thermal fission of $^{235}\text{U}$, over 99% of neutrons are emitted promptly from excited fission fragments within $< 10^{-14}\text{ s}$. However, approximately 0.65% of neutrons are emitted after a radioactive delay.

Certain fission fragments (notably isotopes of bromine and iodine, such as $^{87}\text{Br}$ and $^{137}\text{I}$) undergo $\beta^-$ decay to excited daughter states whose excitation energy exceeds the neutron binding energy $B_n$. The daughter nucleus then de-excites by immediate neutron emission:

$$^{87}_{35}\text{Br} \xrightarrow[\beta^-, T_{1/2}=55.7\text{ s}]{} \left[^{87}_{36}\text{Kr}^*\right] \xrightarrow[\text{instantaneous}]{} ^{86}_{36}\text{Kr} + n$$

The delay in neutron appearance is governed entirely by the radioactive half-life of the $\beta^-$-decaying parent nucleus (the *precursor*).

### 2.2 Six-Group Classification (Keepin 1965)

Because hundreds of distinct fission products emit delayed neutrons, experimental reactor physics groups them into six effective families based on decay half-lives. For thermal fission of $^{235}\text{U}$, Keepin's parameters are:

$$\beta = \sum_{i=1}^6 \beta_i = 0.006502$$

The individual groups span half-lives from $0.23\text{ s}$ to $55.72\text{ s}$, creating a dynamic spectrum of time constants extending over three orders of magnitude.

### 2.3 Reactivity Units & The Dollar

Reactivity $\rho = (k_{\text{eff}}-1)/k_{\text{eff}}$ is commonly expressed in units normalized to the total delayed fraction:

$$\$(\text{dollars}) = \frac{\rho}{\beta}, \quad \text{cents} = 100 \times \frac{\rho}{\beta}$$

- $\$ = 0$: Critical equilibrium ($k_{\text{eff}} = 1$).
- $0 < \$ < 1$: Delayed-supercritical. The chain reaction is supercritical, but controllable on human/mechanical control rod timescales because delayed neutrons are required to sustain multiplication.
- $\$ = 1$: Prompt critical ($\rho = \beta$). The chain reaction is self-sustaining on prompt neutrons alone.
- $\$ > 1$: Prompt-supercritical. Uncontrolled prompt exponential excursion.

---

## 3. The Inhour Equation & Exact Analytical Benchmark

For a constant external reactivity $\rho(t) = \rho_0$ with no external source ($S(t) = 0$), the PRKE constitutes an autonomous linear system of 7 coupled ODEs:

$$\frac{d\mathbf{y}(t)}{dt} = \mathbf{A} \mathbf{y}(t)$$

### 3.1 Characteristic Equation Derivation

Assume modal solutions of the form:

$$n(t) = n_0 e^{\omega t}, \quad C_i(t) = C_{i, 0} e^{\omega t}$$

Substituting into the precursor equations:

$$\omega C_{i, 0} = \frac{\beta_i}{\Lambda} n_0 - \lambda_i C_{i, 0} \implies C_{i, 0} = \frac{\beta_i}{\Lambda (\omega + \lambda_i)} n_0$$

Substituting $C_{i, 0}$ into the neutron equation:

$$\omega n_0 = \frac{\rho - \beta}{\Lambda} n_0 + \sum_{i=1}^6 \lambda_i \frac{\beta_i}{\Lambda (\omega + \lambda_i)} n_0$$

Dividing by $n_0 \neq 0$ and rearranging:

$$\omega \Lambda = \rho - \beta + \sum_{i=1}^6 \frac{\lambda_i \beta_i}{\omega + \lambda_i}$$

Using the identity $\beta = \sum_{i=1}^6 \beta_i$, we rewrite:

$$\rho = \omega \Lambda + \sum_{i=1}^6 \beta_i - \sum_{i=1}^6 \frac{\lambda_i \beta_i}{\omega + \lambda_i} = \omega \Lambda + \sum_{i=1}^6 \beta_i \left( 1 - \frac{\lambda_i}{\omega + \lambda_i} \right)$$

This yields the **Inhour Equation** (from "inverse hour"):

$$\rho(\omega) = \omega \left( \Lambda + \sum_{i=1}^6 \frac{\beta_i}{\omega + \lambda_i} \right)$$

Dividing by $\beta$ gives reactivity in dollars:

$$\$(\omega) = \frac{\omega}{\beta} \left( \Lambda + \sum_{i=1}^6 \frac{\beta_i}{\omega + \lambda_i} \right)$$

### 3.2 Root Structure & Eigenvalue Spectrum

The function $\rho(\omega)$ has 6 simple poles at $\omega = -\lambda_i$ ($i = 1, \dots, 6$). By Rolle's theorem and the strict monotonicity of $\rho(\omega)$ between poles:

$$\frac{d\rho}{d\omega} = \Lambda + \sum_{i=1}^6 \frac{\beta_i \lambda_i}{(\omega + \lambda_i)^2} > 0 \quad \text{for all } \omega \neq -\lambda_i$$

For any specified real reactivity $\rho \in (-\infty, 1)$, there exist exactly 7 real, distinct roots ordered as:

$$\omega_0 > -\lambda_1 > \omega_1 > -\lambda_2 > \omega_2 > -\lambda_3 > \omega_3 > -\lambda_4 > \omega_4 > -\lambda_5 > \omega_5 > -\lambda_6 > \omega_6$$

- **Dominant Root $\omega_0$:**
  - If $\rho > 0$, $\omega_0 > 0$. As $t \to \infty$, $e^{\omega_0 t}$ dominates, driving exponential growth. The asymptotic reactor period is $T = 1/\omega_0$.
  - If $\rho = 0$, $\omega_0 = 0$. The asymptotic state is stationary ($n(t) \to \text{constant}$).
  - If $\rho < 0$, $\omega_0 < 0$ but bounded below by $-\lambda_1 = -0.0124\text{ s}^{-1}$. Even after an instantaneous scram, power decay cannot exceed the decay rate of the longest-lived precursor family ($T_{1/2} = 55.7\text{ s}$).
- **Prompt Root $\omega_6$:**
  - $\omega_6 \approx \frac{\rho - \beta}{\Lambda}$.
  - For $\rho = 0$, $\omega_6 \approx -\frac{\beta}{\Lambda} \approx -130\text{ s}^{-1}$.
  - This mode governs the rapid prompt response with timescale $\tau_{\text{prompt}} \approx \Lambda / (\beta - \rho)$.

### 3.3 Exact Residue Expansion for Constant Step Reactivity

Starting from critical equilibrium with initial population $n_0$ and precursor concentrations $C_i(0) = \frac{\beta_i}{\Lambda \lambda_i} n_0$, the exact analytical solution for $n(t)$ is given by the Laplace transform inversion:

$$n(t) = n_0 \sum_{j=0}^6 A_j e^{\omega_j t}$$

where the modal residue amplitudes $A_j$ are evaluated via Cauchy residue theory as:

$$A_j = \frac{\Lambda + \sum_{i=1}^6 \frac{\beta_i}{\omega_j + \lambda_i}}{\Lambda + \sum_{i=1}^6 \frac{\beta_i \lambda_i}{(\omega_j + \lambda_i)^2}}$$

**Completeness Property:** At $t = 0$:

$$n(0) = n_0 \sum_{j=0}^6 A_j = n_0 \implies \sum_{j=0}^6 A_j = 1$$

This identity provides an exact, machine-precision verification metric for root finders and modal decomposition algorithms.

---

## 4. Prompt Jump Approximation (PJA) & Singular Perturbations

### 4.1 Asymptotic Scaling ($\Lambda \to 0$)

The PRKE contains a small parameter multiplying the derivative:

$$\Lambda \frac{dn}{dt} = (\rho - \beta) n(t) + \Lambda \sum_{i=1}^6 \lambda_i C_i(t)$$

Because $\Lambda \sim 5 \times 10^{-5}\text{ s} \ll 1/\lambda_i \sim 1 - 80\text{ s}$, this is a classical **singularly perturbed system** characterized by boundary layer behavior:
1. **Inner Layer (Prompt Transient):** Rapid relaxation occurring on the timescale $\tau_{\text{prompt}} = \Lambda / (\beta - \rho) \sim 10^{-3} - 10^{-2}\text{ s}$.
2. **Outer Layer (Precursor Evolution):** Slow transient governed by precursor decay on timescales $1/\lambda_i \sim 1 - 100\text{ s}$.

### 4.2 Outer Solution (Quasi-Static Prompt Balance)

In the outer region ($t \gg \tau_{\text{prompt}}$), we set $\Lambda \frac{dn}{dt} \approx 0$:

$$0 \approx (\rho(t) - \beta) n(t) + \Lambda \sum_{i=1}^6 \lambda_i C_i(t) \implies n(t) \approx \frac{\Lambda}{\beta - \rho(t)} \sum_{i=1}^6 \lambda_i C_i(t)$$

Immediately after an instantaneous step insertion $\rho$ at $t = 0^+$, precursor concentrations have not had time to change from their equilibrium values:

$$C_i(0^+) = C_i(0^-) = \frac{\beta_i}{\Lambda \lambda_i} n_0$$

Substituting this into the quasi-static balance:

$$n(0^+) \approx \frac{\Lambda}{\beta - \rho} \sum_{i=1}^6 \lambda_i \left( \frac{\beta_i}{\Lambda \lambda_i} n_0 \right) = \frac{\sum_{i=1}^6 \beta_i}{\beta - \rho} n_0 = \frac{\beta}{\beta - \rho} n_0 = \frac{1}{1 - \$} n_0$$

### 4.3 Physical Consequences

- **Positive Step ($\$ = +0.20$):** In the small-$\Lambda$ asymptotic limit, the PJA predicts $n(0^+) = \frac{1}{1 - 0.20} n_0 = 1.25\, n_0$. The full ODE solution exhibits a rapid prompt response approaching this value (reaching $1.2525$ within $\approx 5\tau_{\text{prompt}} \approx 48\text{ ms}$), after which it transitions to slow delayed-neutron driven growth.
- **Negative Step ($\$ = -0.20$):** In the small-$\Lambda$ asymptotic limit, the PJA predicts $n(0^+) = \frac{1}{1 + 0.20} n_0 = 0.8333\, n_0$ (-16.7% prompt drop; reaching $0.8339$ within $5\tau_{\text{prompt}} \approx 32\text{ ms}$).
- **Reactor Scram ($\$ = -5.00$):** In the small-$\Lambda$ asymptotic limit, the PJA predicts a rapid prompt drop to $n(0^+) = \frac{1}{1 + 5.00} n_0 = \frac{1}{6} n_0 \approx 0.1667\, n_0$ (actual ODE power drops to $0.1672$ within $5\tau_{\text{prompt}} \approx 6.4\text{ ms}$), followed by a persistent decay tail governed by precursor decay constants (slowest half-life $T_{1/2, 1} \approx 55.72\text{ s}$, mean lifetime $\tau_1 \approx 80.65\text{ s}$).

### 4.4 Regime of Validity & Breakdown

The Prompt Jump Approximation is an asymptotic simplification valid under:
1. Sub-prompt-critical reactivity: $|\rho| \ll \beta$ (i.e., $|\$| \ll 1$).
2. Observation times $t \gg \tau_{\text{prompt}} = \frac{\Lambda}{\beta - \rho}$.
3. Slowly varying reactivity insertions ($\frac{d\rho}{dt} \ll \frac{\beta - \rho}{\tau_{\text{prompt}}}$).

The PJA breaks down catastrophically when $\rho \to \beta$ ($\$ \to 1$), where the predicted prompt jump diverges ($n(0^+) \to \infty$). In reality, the prompt derivative $\Lambda dn/dt$ limits the rate of rise to finite, though very rapid, exponential growth.

---

## 5. Prompt-Supercritical Dynamics ($\rho \ge \beta$)

When reactivity reaches or exceeds $1.00\$$ ($\rho \ge \beta$), the fission chain reaction is supercritical on prompt neutrons alone. The contribution of delayed neutron precursors is no longer necessary to sustain multiplication.

### 5.1 Prompt Timescale vs. Delayed Timescale

In the prompt-supercritical regime:

$$\frac{dn}{dt} \approx \frac{\rho - \beta}{\Lambda} n(t)$$

Defining the prompt exponential growth rate:

$$\omega_{\text{prompt}} = \frac{\rho - \beta}{\Lambda}$$

The prompt characteristic timescale is:

$$\tau_{\text{prompt}} = \frac{1}{\omega_{\text{prompt}}} = \frac{\Lambda}{\rho - \beta} = \frac{\Lambda}{(\$ - 1)\beta}$$

### 5.2 Clarification of Timescale: $\rho = +1.05\$$ Case

For the prompt-supercritical benchmark ($\$ = +1.05$ with $\beta = 0.006502$ and $\Lambda = 50\,\mu\text{s}$):

$$\rho - \beta = 0.05 \beta = 0.05 \times 0.006502 = 3.251 \times 10^{-4}\,\Delta k/k$$

$$\omega_{\text{prompt}} = \frac{3.251 \times 10^{-4}}{5.0 \times 10^{-5}\text{ s}} \approx 6.502\text{ s}^{-1}$$

$$\tau_{\text{prompt}} = \frac{1}{6.502\text{ s}^{-1}} \approx 0.1538\text{ s} \approx 154\text{ ms}$$

**Physical Rigor Note:** A prompt-supercritical excursion with 5% prompt excess ($+1.05\$$) does **not** double on a microsecond scale. Its characteristic e-folding period is $\approx 154\text{ ms}$. Over $50\text{ ms}$, the power rises by approximately one order of magnitude ($e^{6.502 \times 0.05} \approx 1.38$ from prompt alone, or $\approx 9.24$ when integrated with the full 7-ODE system). Only when $\rho \gg 2\$$ does $\tau_{\text{prompt}}$ approach the millisecond/sub-millisecond regime.
