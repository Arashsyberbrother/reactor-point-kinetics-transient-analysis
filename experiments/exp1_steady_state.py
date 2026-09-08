"""
Experiment 1: Critical Steady State (Null Transient Verification).

Verifies the mathematical preservation of secular equilibrium over a 1000-second
simulation duration for all four numerical solvers (Implicit Euler, Crank-Nicolson,
BDF2, and adaptive Radau IIA).
"""

import os
import numpy as np
import matplotlib.pyplot as plt

from prke.constants import U235_THERMAL_KEEPIN
from prke.models import PRKESystem, ConstantReactivity
from prke.spectrum import compute_spectrum
from prke.metrics import save_records_to_csv, records_to_markdown
from prke.solvers import (
    ImplicitEulerSolver,
    CrankNicolsonSolver,
    BDF2Solver,
    RadauReferenceSolver,
)


def run_experiment(output_dir_fig: str, output_dir_tab: str):
    """Execute Experiment 1 and export figures and tables."""
    os.makedirs(output_dir_fig, exist_ok=True)
    os.makedirs(output_dir_tab, exist_ok=True)

    data = U235_THERMAL_KEEPIN
    system = PRKESystem(
        nuclear_data=data,
        reactivity=ConstantReactivity(0.0),
        source=0.0,
    )

    n0 = 1.0  # Normalized power
    y0 = system.initial_state(n0)
    t_span = (0.0, 1000.0)
    dt_fixed = 0.05  # 20,000 steps

    # Spectrum analysis
    spec = compute_spectrum(0.0, data)

    # Solvers to benchmark
    solvers = [
        ("Implicit Euler", ImplicitEulerSolver(system), {"dt": dt_fixed}),
        ("Crank-Nicolson", CrankNicolsonSolver(system), {"dt": dt_fixed}),
        ("BDF2", BDF2Solver(system), {"dt": dt_fixed}),
        ("Radau IIA (SciPy)", RadauReferenceSolver(system), {"rtol": 1e-10, "atol": 1e-12}),
    ]

    records = []
    solutions = {}

    for name, solver, kwargs in solvers:
        sol = solver.solve(t_span=t_span, y0=y0, **kwargs)
        solutions[name] = sol

        # Compute maximum relative drifts
        rel_n_drift = float(np.max(np.abs(sol.n - n0)) / n0)

        c0 = y0[1:7]
        max_c_drifts = [
            float(np.max(np.abs(sol.C[:, i] - c0[i])) / c0[i]) for i in range(6)
        ]
        max_overall_c_drift = max(max_c_drifts)

        records.append({
            "Solver": name,
            "Type": "Custom Fixed-Step" if "dt" in kwargs else "Adaptive Reference",
            "Duration (s)": 1000.0,
            "Timestep / Config": f"dt={dt_fixed}s" if "dt" in kwargs else "rtol=1e-10, atol=1e-12",
            "Max Relative Power Drift": rel_n_drift,
            "Max Relative Precursor Drift": max_overall_c_drift,
            "Status": "PASSED" if rel_n_drift < 1e-11 else "DRIFT DETECTED",
        })

    table_path = os.path.join(output_dir_tab, "table_exp1_steady_state.csv")
    save_records_to_csv(records, table_path)
    print(f"[Exp 1] Saved table: {table_path}")
    print(records_to_markdown(records))

    # Generate Figure
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)

    colors = {
        "Implicit Euler": "#1f77b4",
        "Crank-Nicolson": "#ff7f0e",
        "BDF2": "#2ca02c",
        "Radau IIA (SciPy)": "#d62728",
    }
    linestyles = {
        "Implicit Euler": "-",
        "Crank-Nicolson": "--",
        "BDF2": "-.",
        "Radau IIA (SciPy)": ":",
    }

    for name, sol in solutions.items():
        ax1.plot(
            sol.t,
            sol.n,
            label=name,
            color=colors[name],
            linestyle=linestyles[name],
            linewidth=1.5,
        )
        # Residual drift: |n(t) - n0| / n0
        residual = np.abs(sol.n - n0) / n0
        # Replace zero with 1e-16 for log scale
        residual_plot = np.maximum(residual, 1e-16)
        ax2.semilogy(
            sol.t,
            residual_plot,
            label=name,
            color=colors[name],
            linestyle=linestyles[name],
            linewidth=1.5,
        )

    ax1.set_ylabel("Normalized Power $n(t) / n_0$", fontsize=11)
    ax1.set_title("Experiment 1: Critical Steady State (1000 s Null Transient)", fontsize=12, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.6)
    ax1.legend(loc="upper right", framealpha=0.9)
    ax1.set_ylim(0.9999999999, 1.0000000001)

    ax2.set_xlabel("Simulation Time $t$ [s]", fontsize=11)
    ax2.set_ylabel("Relative Drift $|n(t) - n_0| / n_0$", fontsize=11)
    ax2.grid(True, which="both", linestyle="--", alpha=0.6)
    ax2.set_ylim(1e-16, 1e-11)
    ax2.axhline(1e-12, color="gray", linestyle=":", label="Tolerance threshold ($10^{-12}$)")
    ax2.legend(loc="upper right", framealpha=0.9)

    plt.tight_layout()
    fig_path = os.path.join(output_dir_fig, "fig1_steady_state.png")
    plt.savefig(fig_path, dpi=300)
    plt.close()
    print(f"[Exp 1] Saved figure: {fig_path}")

    return records


if __name__ == "__main__":
    base_results = os.path.join(os.path.dirname(__file__), "..", "results")
    run_experiment(
        output_dir_fig=os.path.join(base_results, "figures"),
        output_dir_tab=os.path.join(base_results, "tables"),
    )
