"""
Numerical Convergence Study & Crank-Nicolson Stiff Ringing Analysis.

Performs:
1. Systematic temporal grid refinement across a factor-of-16 range in dt:
   [4e-3, 2e-3, 1e-3, 5e-4, 2.5e-4] s.
2. Evaluates L_inf and L_2 global errors against the exact analytical benchmark
   for the constant step-reactivity case.
3. Computes observed asymptotic convergence rates p_obs for:
   - Backward Euler (target p ~ 1.0)
   - Crank-Nicolson (target p ~ 2.0)
   - BDF2 (target p ~ 2.0)
4. Numerical Ringing Investigation:
   Demonstrates spurious Crank-Nicolson oscillations when dt >> tau_prompt
   on step reactivity insertions due to |R(-inf)| = 1, compared to smooth
   damping by BDF2 and Backward Euler.
"""

import os
import numpy as np
import matplotlib.pyplot as plt

from prke.constants import U235_THERMAL_KEEPIN
from prke.models import PRKESystem, ConstantReactivity, StepReactivity
from prke.inhour import analytical_step_response
from prke.metrics import (
    compute_linf_error,
    compute_l2_error,
    compute_observed_order,
    save_records_to_csv,
    records_to_markdown,
)
from prke.solvers import (
    ImplicitEulerSolver,
    CrankNicolsonSolver,
    BDF2Solver,
)


def run_experiment(output_dir_fig: str, output_dir_tab: str):
    os.makedirs(output_dir_fig, exist_ok=True)
    os.makedirs(output_dir_tab, exist_ok=True)

    data = U235_THERMAL_KEEPIN
    rho_dollars = +0.10
    rho_val = rho_dollars * data.beta
    system = PRKESystem(
        nuclear_data=data,
        reactivity=ConstantReactivity(rho_val),
    )

    n0 = 1.0
    y0 = system.initial_state(n0)
    t_final = 0.5  # 500 ms transient

    # Refinement timesteps
    dts = np.array([4e-3, 2e-3, 1e-3, 5e-4, 2.5e-4])

    # Compute exact analytical benchmark at t_final
    n_exact_end, _ = analytical_step_response(np.array([t_final]), n0, rho_val, data)
    n_exact_final_val = float(n_exact_end[0])

    solvers = {
        "Backward Euler": ImplicitEulerSolver(system),
        "Crank-Nicolson": CrankNicolsonSolver(system),
        "BDF2": BDF2Solver(system),
    }

    results = {name: {"linf": [], "l2": []} for name in solvers}

    for dt in dts:
        for name, solver in solvers.items():
            sol = solver.solve(t_span=(0.0, t_final), y0=y0, dt=dt)
            # Full trajectory benchmark
            n_exact_traj, _ = analytical_step_response(sol.t, n0, rho_val, data)
            linf = compute_linf_error(sol.n, n_exact_traj, scale=n0)
            l2 = compute_l2_error(sol.n, n_exact_traj, scale=n0)
            results[name]["linf"].append(linf)
            results[name]["l2"].append(l2)

    # Compute observed orders
    order_records = []
    for name in solvers:
        mean_p_inf, pairwise_p_inf = compute_observed_order(results[name]["linf"], dts)
        mean_p_l2, pairwise_p_l2 = compute_observed_order(results[name]["l2"], dts)

        for k, dt_val in enumerate(dts):
            order_records.append({
                "Solver": name,
                "dt (s)": dt_val,
                "L_inf Error": results[name]["linf"][k],
                "L_2 Error": results[name]["l2"][k],
                "Observed Order (L_inf)": f"{pairwise_p_inf[k-1]:.3f}" if k > 0 else "—",
                "Observed Order (L_2)": f"{pairwise_p_l2[k-1]:.3f}" if k > 0 else "—",
                "Theoretical Order": 1 if "Euler" in name else 2,
            })

    table_path = os.path.join(output_dir_tab, "table_convergence_study.csv")
    save_records_to_csv(order_records, table_path)
    print(f"[Convergence] Saved table: {table_path}")
    print(records_to_markdown(order_records))

    # --- Ringing Study: Step insertion with coarse dt >> tau_prompt ---
    # At +$0.50, tau_prompt ~ 15 ms. Let dt = 25 ms.
    rho_step_large = 0.50 * data.beta
    sys_ringing = PRKESystem(data, StepReactivity(rho_step_large, t_step=0.0))
    y0_ring = sys_ringing.initial_state(n0)
    dt_coarse = 0.02  # 20 ms
    t_ring_span = (0.0, 0.40)

    sol_cn_ring = CrankNicolsonSolver(sys_ringing).solve(t_ring_span, y0_ring, dt=dt_coarse)
    sol_bdf2_ring = BDF2Solver(sys_ringing).solve(t_ring_span, y0_ring, dt=dt_coarse)
    sol_euler_ring = ImplicitEulerSolver(sys_ringing).solve(t_ring_span, y0_ring, dt=dt_coarse)

    t_fine = np.linspace(0.0, 0.40, 1000)
    n_exact_ring, _ = analytical_step_response(t_fine, n0, rho_step_large, data)

    # Figure: 2 panels (Convergence plot + Ringing plot)
    fig, (ax_conv, ax_ring) = plt.subplots(1, 2, figsize=(13, 5.5))

    colors = {"Backward Euler": "#1f77b4", "Crank-Nicolson": "#ff7f0e", "BDF2": "#2ca02c"}
    markers = {"Backward Euler": "s-", "Crank-Nicolson": "o-", "BDF2": "^-"}

    # Panel 1: Log-log convergence
    for name in solvers:
        ax_conv.loglog(
            dts,
            results[name]["linf"],
            markers[name],
            color=colors[name],
            linewidth=2.0,
            markersize=7,
            label=f"{name}",
        )

    # Reference slope lines
    dt_ref = np.array([2.5e-4, 4e-3])
    ax_conv.loglog(dt_ref, 1e-2 * (dt_ref / dt_ref[0]) ** 1.0, "k:", alpha=0.6, label="Slope O(dt) [1st Order]")
    ax_conv.loglog(dt_ref, 1e-5 * (dt_ref / dt_ref[0]) ** 2.0, "k--", alpha=0.6, label="Slope O(dt^2) [2nd Order]")

    ax_conv.set_xlabel("Timestep $\\Delta t$ [s]", fontsize=11)
    ax_conv.set_ylabel("$L_\\infty$ Global Error Norm", fontsize=11)
    ax_conv.set_title("A. Temporal Convergence Verification", fontsize=11, fontweight="bold")
    ax_conv.grid(True, which="both", linestyle="--", alpha=0.6)
    ax_conv.legend(loc="lower right", framealpha=0.9)

    # Panel 2: Crank-Nicolson Ringing Demonstration
    ax_ring.plot(t_fine * 1000, n_exact_ring, "k-", linewidth=2.5, label="Exact Analytical Benchmark")
    ax_ring.plot(sol_cn_ring.t * 1000, sol_cn_ring.n, "o-", color=colors["Crank-Nicolson"], label=f"Crank-Nicolson (dt={dt_coarse*1000:.0f}ms)")
    ax_ring.plot(sol_bdf2_ring.t * 1000, sol_bdf2_ring.n, "^-", color=colors["BDF2"], label=f"BDF2 (dt={dt_coarse*1000:.0f}ms)")
    ax_ring.plot(sol_euler_ring.t * 1000, sol_euler_ring.n, "s--", color=colors["Backward Euler"], label=f"Backward Euler (dt={dt_coarse*1000:.0f}ms)")

    ax_ring.set_xlabel("Time $t$ [ms]", fontsize=11)
    ax_ring.set_ylabel("Normalized Power $n(t) / n_0$", fontsize=11)
    ax_ring.set_title(f"B. Crank-Nicolson Ringing under Coarse $\\Delta t > \\tau_{{prompt}}$", fontsize=11, fontweight="bold")
    ax_ring.grid(True, linestyle="--", alpha=0.6)
    ax_ring.legend(loc="lower right", framealpha=0.9)

    fig.suptitle("Convergence Study and Stiff Mode Ringing Analysis", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig_path = os.path.join(output_dir_fig, "fig7_convergence_study.png")
    plt.savefig(fig_path, dpi=300)
    plt.close()
    print(f"[Convergence] Saved figure: {fig_path}")

    return order_records


if __name__ == "__main__":
    base_results = os.path.join(os.path.dirname(__file__), "..", "results")
    run_experiment(
        output_dir_fig=os.path.join(base_results, "figures"),
        output_dir_tab=os.path.join(base_results, "tables"),
    )
