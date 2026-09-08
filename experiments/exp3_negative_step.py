"""
Experiment 3: Negative Step Reactivity Insertion (-$0.20).

Evaluates the negative step response:
1. Prompt drop: instantaneous drop from n0 to n0 / (1 + |$|) within ~20 ms.
2. Delayed precursor-governed decay: gradual decay characterized by negative period T = -113.5 s.

Compares:
- Exact analytical benchmark for the constant step-reactivity case
- High-accuracy numerical reference solution (Radau IIA)
- Custom BDF2, Crank-Nicolson, and Implicit Euler solvers
- Prompt Jump Approximation (PJA) asymptotic sanity check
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
    rho_dollars = -0.20
    rho_step = rho_dollars * data.beta
    system = PRKESystem(
        nuclear_data=data,
        reactivity=StepReactivity(rho_step=rho_step, t_step=0.0),
    )

    n0 = 1.0
    y0 = system.initial_state(n0)
    t_span = (0.0, 50.0)
    dt_fine = 1e-3  # 1 ms

    spec = compute_spectrum(rho_step, data)
    omega_0 = spec.roots[0]
    period_asymp = spec.periods[0]
    tau_prompt = spec.tau_prompt

    t_dense = np.linspace(0.0, 50.0, 5001)
    sol_radau = RadauReferenceSolver(system).solve(
        t_span=t_span, y0=y0, t_eval=t_dense, rtol=1e-10, atol=1e-12
    )
    sol_bdf2 = BDF2Solver(system).solve(t_span=t_span, y0=y0, dt=dt_fine)
    sol_cn = CrankNicolsonSolver(system).solve(t_span=t_span, y0=y0, dt=dt_fine)
    sol_euler = ImplicitEulerSolver(system).solve(t_span=t_span, y0=y0, dt=dt_fine)

    n_exact_dense, _ = analytical_step_response(t_dense, n0, rho_step, data)
    n_exact_fixed, _ = analytical_step_response(sol_bdf2.t, n0, rho_step, data)

    linf_radau = compute_linf_error(sol_radau.n, n_exact_dense, scale=n0)
    linf_bdf2 = compute_linf_error(sol_bdf2.n, n_exact_fixed, scale=n0)
    linf_cn = compute_linf_error(sol_cn.n, n_exact_fixed, scale=n0)
    linf_euler = compute_linf_error(sol_euler.n, n_exact_fixed, scale=n0)

    pja_report = evaluate_prompt_jump_sanity(
        t_array=sol_radau.t,
        n_array=sol_radau.n,
        n0=n0,
        rho_step=rho_step,
        nuclear_data=data,
    )

    records = [
        {
            "Quantity": "Reactivity Insertion",
            "Value": f"{rho_dollars:.2f} $ ({rho_step:.6e} Delta k/k)",
            "Notes": "Negative sub-prompt-critical step",
        },
        {
            "Quantity": "Dominant Eigenvalue omega_0",
            "Value": f"{omega_0:+.6e} s^-1",
            "Notes": "Dominant delayed decay root",
        },
        {
            "Quantity": "Asymptotic Reactor Period T",
            "Value": f"{period_asymp:.4f} s",
            "Notes": "Negative asymptotic period",
        },
        {
            "Quantity": "Prompt Timescale tau_prompt",
            "Value": f"{tau_prompt:.6e} s",
            "Notes": "Lambda / (beta + |rho|)",
        },
        {
            "Quantity": "Prompt Drop (PJA Asymptotic Limit)",
            "Value": f"{pja_report['n_PJA_asymptotic_theoretical']:.6f}",
            "Notes": "n0 / (1 + |$|)",
        },
        {
            "Quantity": "Numerical Power at 5*tau_prompt",
            "Value": f"{pja_report['n_numerical_at_t_eval']:.6f}",
            "Notes": f"Evaluated at t={pja_report['t_eval_actual (s)']:.4e} s",
        },
        {
            "Quantity": "PJA vs Numerical Discrepancy",
            "Value": f"{pja_report['normalized_discrepancy']:.4e} ({pja_report['normalized_discrepancy']*100:.3f}%)",
            "Notes": "Asymptotic sanity check",
        },
        {
            "Quantity": "Radau vs Exact Analytical Benchmark Linf",
            "Value": f"{linf_radau:.4e}",
            "Notes": "Adaptive reference accuracy",
        },
        {
            "Quantity": "BDF2 vs Exact Analytical Benchmark Linf",
            "Value": f"{linf_bdf2:.4e}",
            "Notes": f"dt={dt_fine} s",
        },
        {
            "Quantity": "Crank-Nicolson vs Exact Benchmark Linf",
            "Value": f"{linf_cn:.4e}",
            "Notes": f"dt={dt_fine} s",
        },
        {
            "Quantity": "Implicit Euler vs Exact Benchmark Linf",
            "Value": f"{linf_euler:.4e}",
            "Notes": f"dt={dt_fine} s",
        },
    ]

    table_path = os.path.join(output_dir_tab, "table_exp3_negative_step.csv")
    save_records_to_csv(records, table_path)
    print(f"[Exp 3] Saved table: {table_path}")
    print(records_to_markdown(records))

    fig, (ax_full, ax_zoom) = plt.subplots(1, 2, figsize=(13, 5.5))

    # Panel 1: Full 50s decay
    ax_full.plot(t_dense, n_exact_dense, "k-", linewidth=2.5, label="Exact Analytical Benchmark")
    ax_full.plot(sol_radau.t, sol_radau.n, "r--", linewidth=1.8, label="Radau IIA Reference")
    ax_full.plot(sol_bdf2.t[::50], sol_bdf2.n[::50], "go", markersize=3, label=f"BDF2 (dt={dt_fine}s)")
    ax_full.plot(sol_cn.t[::50], sol_cn.n[::50], "b^", markersize=3, label=f"Crank-Nicolson (dt={dt_fine}s)")

    ax_full.set_xlabel("Time $t$ [s]", fontsize=11)
    ax_full.set_ylabel("Normalized Power $n(t) / n_0$", fontsize=11)
    ax_full.set_title("A. Full Transient Decay (50 s)", fontsize=11, fontweight="bold")
    ax_full.grid(True, linestyle="--", alpha=0.6)
    ax_full.legend(loc="upper right", framealpha=0.9)
    ax_full.set_ylim(0.4, 1.05)

    # Panel 2: Prompt drop initial boundary layer (0 to 0.05 s)
    t_zoom_mask = t_dense <= 0.05
    ax_zoom.plot(
        t_dense[t_zoom_mask] * 1000,
        n_exact_dense[t_zoom_mask],
        "k-",
        linewidth=2.5,
        label="Exact Analytical Benchmark",
    )
    ax_zoom.plot(
        sol_radau.t[sol_radau.t <= 0.05] * 1000,
        sol_radau.n[sol_radau.t <= 0.05],
        "r--",
        linewidth=1.8,
        label="Radau IIA Reference",
    )
    mask_bdf2_zoom = sol_bdf2.t <= 0.05
    ax_zoom.plot(
        sol_bdf2.t[mask_bdf2_zoom] * 1000,
        sol_bdf2.n[mask_bdf2_zoom],
        "go",
        markersize=4,
        label=f"BDF2 (dt={dt_fine}s)",
    )

    n_pja = pja_report["n_PJA_asymptotic_theoretical"]
    ax_zoom.axhline(
        n_pja,
        color="purple",
        linestyle=":",
        linewidth=2.0,
        label=f"PJA Asymptotic Limit ($n/n_0 = {n_pja:.4f}$)",
    )
    ax_zoom.axvline(
        tau_prompt * 1000,
        color="gray",
        linestyle="--",
        alpha=0.7,
        label=f"$\\tau_{{prompt}} = {tau_prompt*1000:.1f}$ ms",
    )

    ax_zoom.set_xlabel("Time $t$ [ms]", fontsize=11)
    ax_zoom.set_ylabel("Normalized Power $n(t) / n_0$", fontsize=11)
    ax_zoom.set_title("B. Prompt Drop Boundary Layer ($t \\leq 50$ ms)", fontsize=11, fontweight="bold")
    ax_zoom.grid(True, linestyle="--", alpha=0.6)
    ax_zoom.legend(loc="upper right", framealpha=0.9)
    ax_zoom.set_ylim(0.78, 1.02)

    fig.suptitle(
        f"Experiment 3: Negative Step Reactivity Transient ({rho_dollars:.2f} $)",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout()
    fig_path = os.path.join(output_dir_fig, "fig3_negative_step.png")
    plt.savefig(fig_path, dpi=300)
    plt.close()
    print(f"[Exp 3] Saved figure: {fig_path}")

    return records


if __name__ == "__main__":
    base_results = os.path.join(os.path.dirname(__file__), "..", "results")
    run_experiment(
        output_dir_fig=os.path.join(base_results, "figures"),
        output_dir_tab=os.path.join(base_results, "tables"),
    )
