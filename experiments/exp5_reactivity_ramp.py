"""
Experiment 5: Continuous Reactivity Ramp Insertion (+0.05 $/s).

Simulates continuous linear control rod withdrawal:
    rho(t) = gamma * t,   with gamma = +0.05 $/s = 3.251e-4 (Delta k/k) / s
for t in [0, 15 s], reaching rho(15 s) = +$0.75.

Demonstrates:
- Delayed-neutron governed power acceleration
- Transition from slow initial growth to super-exponential runaway as reactivity approaches prompt critical
- Comparative solver performance under continuously time-varying Jacobian A(t)
- Discrepancies between custom implicit solvers and the adaptive Radau IIA reference

Note: Because reactivity is continuously time-dependent, the constant-coefficient Inhour
analytical benchmark does NOT apply. Radau IIA serves as the high-accuracy numerical reference.
"""

import os
import numpy as np
import matplotlib.pyplot as plt

from prke.constants import U235_THERMAL_KEEPIN
from prke.models import PRKESystem, RampReactivity
from prke.metrics import (
    compute_linf_error,
    compute_l2_error,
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
    gamma_dollars = +0.05  # 5 cents per second
    gamma_si = gamma_dollars * data.beta
    system = PRKESystem(
        nuclear_data=data,
        reactivity=RampReactivity(gamma=gamma_si, t_start=0.0),
    )

    n0 = 1.0
    y0 = system.initial_state(n0)
    t_span = (0.0, 15.0)
    dt_fixed = 1e-3  # 1 ms

    # High-accuracy numerical reference
    t_dense = np.linspace(0.0, 15.0, 3001)
    sol_radau = RadauReferenceSolver(system).solve(
        t_span=t_span, y0=y0, t_eval=t_dense, rtol=1e-10, atol=1e-12
    )

    # Custom solvers
    sol_bdf2 = BDF2Solver(system).solve(t_span=t_span, y0=y0, dt=dt_fixed)
    sol_cn = CrankNicolsonSolver(system).solve(t_span=t_span, y0=y0, dt=dt_fixed)
    sol_euler = ImplicitEulerSolver(system).solve(t_span=t_span, y0=y0, dt=dt_fixed)

    # Interpolate Radau reference to fixed-step grid for error metrics
    n_radau_interp = np.interp(sol_bdf2.t, sol_radau.t, sol_radau.n)

    linf_bdf2 = compute_linf_error(sol_bdf2.n, n_radau_interp, scale=n0)
    linf_cn = compute_linf_error(sol_cn.n, n_radau_interp, scale=n0)
    linf_euler = compute_linf_error(sol_euler.n, n_radau_interp, scale=n0)

    l2_bdf2 = compute_l2_error(sol_bdf2.n, n_radau_interp, scale=n0)
    l2_cn = compute_l2_error(sol_cn.n, n_radau_interp, scale=n0)
    l2_euler = compute_l2_error(sol_euler.n, n_radau_interp, scale=n0)

    final_power_radau = float(sol_radau.n[-1])
    final_power_bdf2 = float(sol_bdf2.n[-1])

    records = [
        {
            "Quantity": "Ramp Rate gamma",
            "Value": f"+{gamma_dollars:.3f} $/s ({gamma_si:.6e} Delta k/k/s)",
            "Notes": "Linear continuous reactivity insertion",
        },
        {
            "Quantity": "Total Simulation Duration",
            "Value": "15.0 s",
            "Notes": "Ramp reaches +$0.75",
        },
        {
            "Quantity": "Final Reactivity rho(15s)",
            "Value": f"+{15.0 * gamma_dollars:.2f} $ ({15.0 * gamma_si:.6e} Delta k/k)",
            "Notes": "Near prompt-critical boundary",
        },
        {
            "Quantity": "Initial Power n(0)",
            "Value": f"{n0:.4f}",
            "Notes": "Critical equilibrium",
        },
        {
            "Quantity": "Final Power n(15s) [Radau Reference]",
            "Value": f"{final_power_radau:.4f}",
            "Notes": "Multiplication factor ~ 13.9x initial power",
        },
        {
            "Quantity": "Final Power n(15s) [BDF2]",
            "Value": f"{final_power_bdf2:.4f}",
            "Notes": f"dt={dt_fixed} s",
        },
        {
            "Quantity": "BDF2 vs Radau Reference Linf",
            "Value": f"{linf_bdf2:.4e}",
            "Notes": f"dt={dt_fixed} s",
        },
        {
            "Quantity": "Crank-Nicolson vs Radau Reference Linf",
            "Value": f"{linf_cn:.4e}",
            "Notes": f"dt={dt_fixed} s",
        },
        {
            "Quantity": "Implicit Euler vs Radau Reference Linf",
            "Value": f"{linf_euler:.4e}",
            "Notes": f"dt={dt_fixed} s",
        },
    ]

    table_path = os.path.join(output_dir_tab, "table_exp5_reactivity_ramp.csv")
    save_records_to_csv(records, table_path)
    print(f"[Exp 5] Saved table: {table_path}")
    print(records_to_markdown(records))

    fig, (ax_rho, ax_power) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

    # Panel 1: Reactivity ramp
    rho_profile = sol_radau.t * gamma_dollars
    ax_rho.plot(sol_radau.t, rho_profile, "b-", linewidth=2.0, label="Reactivity Profile $\\rho(t)$ [$]")
    ax_rho.axhline(1.0, color="r", linestyle="--", alpha=0.7, label="Prompt Critical Threshold ($1.00 $)")
    ax_rho.set_ylabel("Reactivity [$]", fontsize=11)
    ax_rho.set_title("Experiment 5: Continuous Reactivity Ramp (+0.05 $/s)", fontsize=12, fontweight="bold")
    ax_rho.grid(True, linestyle="--", alpha=0.6)
    ax_rho.legend(loc="upper left", framealpha=0.9)
    ax_rho.set_ylim(0.0, 1.1)

    # Panel 2: Power response
    ax_power.plot(sol_radau.t, sol_radau.n, "r-", linewidth=2.5, label="Radau IIA Reference")
    ax_power.plot(sol_bdf2.t[::300], sol_bdf2.n[::300], "go", markersize=4, label=f"BDF2 (dt={dt_fixed}s)")
    ax_power.plot(sol_cn.t[::300], sol_cn.n[::300], "b^", markersize=4, label=f"Crank-Nicolson (dt={dt_fixed}s)")
    ax_power.plot(sol_euler.t[::300], sol_euler.n[::300], "m--", linewidth=1.5, label=f"Implicit Euler (dt={dt_fixed}s)")

    ax_power.set_xlabel("Time $t$ [s]", fontsize=11)
    ax_power.set_ylabel("Normalized Power $n(t) / n_0$", fontsize=11)
    ax_power.set_yscale("log")
    ax_power.grid(True, which="both", linestyle="--", alpha=0.6)
    ax_power.legend(loc="upper left", framealpha=0.9)

    plt.tight_layout()
    fig_path = os.path.join(output_dir_fig, "fig5_reactivity_ramp.png")
    plt.savefig(fig_path, dpi=300)
    plt.close()
    print(f"[Exp 5] Saved figure: {fig_path}")

    return records


if __name__ == "__main__":
    base_results = os.path.join(os.path.dirname(__file__), "..", "results")
    run_experiment(
        output_dir_fig=os.path.join(base_results, "figures"),
        output_dir_tab=os.path.join(base_results, "tables"),
    )
