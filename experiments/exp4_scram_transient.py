"""
Experiment 4: Reactor Scram / Large Negative Shutdown Transient (-$5.00).

Simulates rapid safety shutdown (SCRAM) via negative reactivity insertion rho = -$5.00:
1. Immediate prompt drop in power: n(0+) / n0 ~ 1 / (1 + |$|) = 0.1667 within ~5 ms.
2. Delayed precursor decay tail: power decays in multiple distinct stages corresponding
   to the progressive die-away of the 6 precursor groups, ultimately asymptoting to the
   characteristic -80.65 s stable period of Group 1 (Br-87, T_1/2 = 55.72 s).

Compares:
- Exact analytical benchmark for the constant step-reactivity case
- Radau IIA reference solution
- Custom BDF2, Crank-Nicolson, and Implicit Euler solvers
"""

import os
import numpy as np
import matplotlib.pyplot as plt

from prke.constants import U235_THERMAL_KEEPIN
from prke.models import PRKESystem, StepReactivity
from prke.inhour import analytical_step_response
from prke.spectrum import compute_spectrum
from prke.metrics import (
    compute_linf_error,
    evaluate_prompt_jump_sanity,
    save_records_to_csv,
    records_to_markdown,
)
from prke.solvers import (
    ImplicitEulerSolver,
    CrankNicolsonSolver,
    BDF2Solver,
    RadauReferenceSolver,
)


def run_experiment(output_dir_fig: str, output_dir_tab: str):
    os.makedirs(output_dir_fig, exist_ok=True)
    os.makedirs(output_dir_tab, exist_ok=True)

    data = U235_THERMAL_KEEPIN
    rho_dollars = -5.00
    rho_scram = rho_dollars * data.beta
    system = PRKESystem(
        nuclear_data=data,
        reactivity=StepReactivity(rho_step=rho_scram, t_step=0.0),
    )

    n0 = 1.0
    y0 = system.initial_state(n0)
    t_span = (0.0, 200.0)
    dt_fixed = 1e-3  # 1 ms

    spec = compute_spectrum(rho_scram, data)
    omega_0 = spec.roots[0]
    period_asymp = spec.periods[0]
    tau_prompt = spec.tau_prompt

    t_dense = np.linspace(0.0, 200.0, 5001)
    sol_radau = RadauReferenceSolver(system).solve(
        t_span=t_span, y0=y0, t_eval=t_dense, rtol=1e-10, atol=1e-12
    )
    sol_bdf2 = BDF2Solver(system).solve(t_span=t_span, y0=y0, dt=dt_fixed)
    sol_cn = CrankNicolsonSolver(system).solve(t_span=t_span, y0=y0, dt=dt_fixed)
    sol_euler = ImplicitEulerSolver(system).solve(t_span=t_span, y0=y0, dt=dt_fixed)

    n_exact_dense, _ = analytical_step_response(t_dense, n0, rho_scram, data)
    n_exact_fixed, _ = analytical_step_response(sol_bdf2.t, n0, rho_scram, data)

    linf_radau = compute_linf_error(sol_radau.n, n_exact_dense, scale=n0)
    linf_bdf2 = compute_linf_error(sol_bdf2.n, n_exact_fixed, scale=n0)
    linf_cn = compute_linf_error(sol_cn.n, n_exact_fixed, scale=n0)
    linf_euler = compute_linf_error(sol_euler.n, n_exact_fixed, scale=n0)

    # Evaluate PJA on fine 1ms grid to capture the fast ~6.4 ms prompt drop
    pja_report = evaluate_prompt_jump_sanity(
        t_array=sol_bdf2.t,
        n_array=sol_bdf2.n,
        n0=n0,
        rho_step=rho_scram,
        nuclear_data=data,
    )

    records = [
        {
            "Quantity": "Scram Reactivity Insertion",
            "Value": f"{rho_dollars:.2f} $ ({rho_scram:.6e} Delta k/k)",
            "Notes": "Deep subcritical shutdown",
        },
        {
            "Quantity": "Dominant Eigenvalue omega_0",
            "Value": f"{omega_0:+.6e} s^-1",
            "Notes": "Governed by longest-lived precursor lambda_1=0.0124 s^-1",
        },
        {
            "Quantity": "Asymptotic Reactor Period T",
            "Value": f"{period_asymp:.4f} s",
            "Notes": "Asymptotic stable shutdown decay period",
        },
        {
            "Quantity": "Prompt Timescale tau_prompt",
            "Value": f"{tau_prompt:.6e} s",
            "Notes": "Lambda / (beta + |rho|)",
        },
        {
            "Quantity": "Prompt Drop (PJA Asymptotic Limit)",
            "Value": f"{pja_report['n_PJA_asymptotic_theoretical']:.6f}",
            "Notes": "n0 / (1 + 5) = 1/6",
        },
        {
            "Quantity": "Numerical Power at 5*tau_prompt",
            "Value": f"{pja_report['n_numerical_at_t_eval']:.6f}",
            "Notes": f"Evaluated at t={pja_report['t_eval_actual (s)']:.4e} s",
        },
        {
            "Quantity": "Radau vs Exact Analytical Benchmark Linf",
            "Value": f"{linf_radau:.4e}",
            "Notes": "Adaptive reference accuracy over 200 s",
        },
        {
            "Quantity": "BDF2 vs Exact Analytical Benchmark Linf",
            "Value": f"{linf_bdf2:.4e}",
            "Notes": f"dt={dt_fixed} s",
        },
        {
            "Quantity": "Crank-Nicolson vs Exact Benchmark Linf",
            "Value": f"{linf_cn:.4e}",
            "Notes": f"dt={dt_fixed} s",
        },
        {
            "Quantity": "Implicit Euler vs Exact Benchmark Linf",
            "Value": f"{linf_euler:.4e}",
            "Notes": f"dt={dt_fixed} s",
        },
    ]

    table_path = os.path.join(output_dir_tab, "table_exp4_scram_transient.csv")
    save_records_to_csv(records, table_path)
    print(f"[Exp 4] Saved table: {table_path}")
    print(records_to_markdown(records))

    fig, (ax_full, ax_initial) = plt.subplots(1, 2, figsize=(13, 5.5))

    # Panel 1: Full 200s decay on semilog scale
    ax_full.plot(t_dense, n_exact_dense, "k-", linewidth=2.5, label="Exact Analytical Benchmark")
    ax_full.plot(sol_radau.t, sol_radau.n, "r--", linewidth=1.8, label="Radau IIA Reference")
    ax_full.plot(sol_bdf2.t[::500], sol_bdf2.n[::500], "go", markersize=3, label=f"BDF2 (dt={dt_fixed}s)")
    ax_full.plot(sol_cn.t[::500], sol_cn.n[::500], "b^", markersize=3, label=f"Crank-Nicolson (dt={dt_fixed}s)")

    # Plot asymptotic exponential slope for comparison: exp(omega_0 * t)
    t_tail = np.linspace(80.0, 200.0, 100)
    # Match tail at t=100
    n_tail = n_exact_dense[np.argmin(np.abs(t_dense - 100.0))] * np.exp(omega_0 * (t_tail - 100.0))
    ax_full.plot(t_tail, n_tail, "m:", linewidth=2.0, label=f"Asymptotic Group 1 Slope ($T={period_asymp:.1f}$ s)")

    ax_full.set_xlabel("Time $t$ [s]", fontsize=11)
    ax_full.set_ylabel("Normalized Power $n(t) / n_0$ (log scale)", fontsize=11)
    ax_full.set_title("A. Multi-Decade Scram Decay (0 to 200 s)", fontsize=11, fontweight="bold")
    ax_full.set_yscale("log")
    ax_full.grid(True, which="both", linestyle="--", alpha=0.6)
    ax_full.legend(loc="upper right", framealpha=0.9)
    ax_full.set_ylim(1e-4, 1.2)

    # Panel 2: Early prompt drop (0 to 2 s on linear scale)
    t_early_mask = t_dense <= 2.0
    ax_initial.plot(
        t_dense[t_early_mask],
        n_exact_dense[t_early_mask],
        "k-",
        linewidth=2.5,
        label="Exact Analytical Benchmark",
    )
    ax_initial.plot(
        sol_radau.t[sol_radau.t <= 2.0],
        sol_radau.n[sol_radau.t <= 2.0],
        "r--",
        linewidth=1.8,
        label="Radau IIA Reference",
    )
    mask_bdf2_early = sol_bdf2.t <= 2.0
    ax_initial.plot(
        sol_bdf2.t[mask_bdf2_early][::20],
        sol_bdf2.n[mask_bdf2_early][::20],
        "go",
        markersize=4,
        label=f"BDF2 (dt={dt_fixed}s)",
    )

    n_pja = pja_report["n_PJA_asymptotic_theoretical"]
    ax_initial.axhline(
        n_pja,
        color="purple",
        linestyle=":",
        linewidth=2.0,
        label=f"PJA Asymptotic ($n/n_0 = {n_pja:.4f}$)",
    )
    ax_initial.axvline(
        tau_prompt * 1000 / 1000,
        color="gray",
        linestyle="--",
        alpha=0.7,
        label=f"$\\tau_{{prompt}} = {tau_prompt*1000:.2f}$ ms",
    )

    ax_initial.set_xlabel("Time $t$ [s]", fontsize=11)
    ax_initial.set_ylabel("Normalized Power $n(t) / n_0$", fontsize=11)
    ax_initial.set_title("B. Prompt Drop Phase ($t \\leq 2$ s)", fontsize=11, fontweight="bold")
    ax_initial.grid(True, linestyle="--", alpha=0.6)
    ax_initial.legend(loc="upper right", framealpha=0.9)
    ax_initial.set_ylim(0.0, 1.05)

    fig.suptitle(
        f"Experiment 4: Reactor Scram Transient ({rho_dollars:.2f} $)",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout()
    fig_path = os.path.join(output_dir_fig, "fig4_scram_transient.png")
    plt.savefig(fig_path, dpi=300)
    plt.close()
    print(f"[Exp 4] Saved figure: {fig_path}")

    return records


if __name__ == "__main__":
    base_results = os.path.join(os.path.dirname(__file__), "..", "results")
    run_experiment(
        output_dir_fig=os.path.join(base_results, "figures"),
        output_dir_tab=os.path.join(base_results, "tables"),
    )
