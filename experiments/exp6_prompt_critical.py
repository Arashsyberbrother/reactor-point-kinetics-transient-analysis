"""
Experiment 6: Prompt Critical Reactivity Excursion (+$1.05).

Investigates the prompt-critical regime (rho >= beta, $ >= 1.00):
- Reactivity: rho = +1.05 * beta = 6.8271e-3 Delta k/k (5% prompt-supercritical excess).
- Physics: At and beyond $1.00, the prompt fission chain alone is multiplying
  independent of delayed-neutron precursor emissions (prompt supercriticality).
- Characterization: Prompt-dominated exponential growth with a characteristic timescale
  of approximately 154 ms for the chosen 5% prompt-supercritical excess:
      omega_prompt ~ (rho - beta) / Lambda = (0.05 * beta) / Lambda ~ +6.502 s^-1
      tau_prompt = 1 / omega_prompt ~ 0.1538 s = 153.8 ms

Compares:
- Adaptive Radau IIA reference solver (high-accuracy numerical reference)
- Custom BDF2 solver (with fine dt = 50 microseconds to resolve fast dynamics)
- Simplified pure-prompt asymptotic growth model: n_prompt(t) = n0 * exp((rho - beta) * t / Lambda)
"""

import os
import numpy as np
import matplotlib.pyplot as plt

from prke.constants import U235_THERMAL_KEEPIN
from prke.models import PRKESystem, ConstantReactivity
from prke.solvers import BDF2Solver, RadauReferenceSolver
from prke.metrics import compute_linf_error, save_records_to_csv, records_to_markdown


def run_experiment(output_dir_fig: str, output_dir_tab: str):
    os.makedirs(output_dir_fig, exist_ok=True)
    os.makedirs(output_dir_tab, exist_ok=True)

    data = U235_THERMAL_KEEPIN
    rho_dollars = +1.05
    rho_val = rho_dollars * data.beta
    system = PRKESystem(
        nuclear_data=data,
        reactivity=ConstantReactivity(rho_val),
    )

    n0 = 1.0
    y0 = system.initial_state(n0)
    t_span = (0.0, 0.05)  # 50 milliseconds
    dt_fine = 5e-5        # 50 microseconds

    # Dominant prompt eigenvalue approximation
    omega_prompt_approx = (rho_val - data.beta) / data.Lambda  # +6.502 s^-1
    period_prompt_approx = 1.0 / omega_prompt_approx

    # Reference solver (Radau IIA)
    t_dense = np.linspace(0.0, 0.05, 1001)
    sol_radau = RadauReferenceSolver(system).solve(
        t_span=t_span, y0=y0, t_eval=t_dense, rtol=1e-10, atol=1e-12
    )

    # Custom BDF2
    sol_bdf2 = BDF2Solver(system).solve(t_span=t_span, y0=y0, dt=dt_fine)

    # Simplified pure-prompt analytic model
    n_pure_prompt = n0 * np.exp(omega_prompt_approx * t_dense)

    # Error comparison BDF2 vs Radau
    n_radau_interp = np.interp(sol_bdf2.t, sol_radau.t, sol_radau.n)
    linf_bdf2_radau = compute_linf_error(sol_bdf2.n, n_radau_interp, scale=n0)

    final_power_radau = float(sol_radau.n[-1])
    final_power_prompt_approx = float(n_pure_prompt[-1])

    records = [
        {
            "Quantity": "Reactivity Insertion",
            "Value": f"+{rho_dollars:.2f} $ ({rho_val:.6e} Delta k/k)",
            "Notes": "Prompt supercritical regime ($ >= 1.00)",
        },
        {
            "Quantity": "Total Delayed Fraction beta",
            "Value": f"{data.beta:.6e}",
            "Notes": "Prompt critical threshold",
        },
        {
            "Quantity": "Prompt Generation Time Lambda",
            "Value": f"{data.Lambda:.4e} s",
            "Notes": "50 microseconds",
        },
        {
            "Quantity": "Approximate Prompt Growth Rate",
            "Value": f"{omega_prompt_approx:+.4f} s^-1",
            "Notes": "(rho - beta) / Lambda",
        },
        {
            "Quantity": "Approximate Prompt Period",
            "Value": f"{period_prompt_approx:.4f} s",
            "Notes": "1 / omega_prompt",
        },
        {
            "Quantity": "Simulation Duration",
            "Value": "50.0 ms (0.05 s)",
            "Notes": "Prompt-dominated transient with characteristic timescale ~154 ms (tau_prompt = 153.8 ms)",
        },
        {
            "Quantity": "Final Power n(50ms) [Radau Reference]",
            "Value": f"{final_power_radau:.4f}",
            "Notes": "Full 7-ODE numerical solution including early precursor emissions",
        },
        {
            "Quantity": "Final Power n(50ms) [Pure Prompt Model]",
            "Value": f"{final_power_prompt_approx:.4f}",
            "Notes": "n0 * exp((rho - beta)*t / Lambda)",
        },
        {
            "Quantity": "BDF2 vs Radau Reference Linf",
            "Value": f"{linf_bdf2_radau:.4e}",
            "Notes": f"Fine numerical timestep dt={dt_fine*1e6:.1f} microseconds (resolves tau_prompt ~ 154 ms)",
        },
    ]

    table_path = os.path.join(output_dir_tab, "table_exp6_prompt_critical.csv")
    save_records_to_csv(records, table_path)
    print(f"[Exp 6] Saved table: {table_path}")
    print(records_to_markdown(records))

    fig, ax = plt.subplots(figsize=(9, 6))

    ax.plot(sol_radau.t * 1000, sol_radau.n, "r-", linewidth=2.5, label="Radau IIA Reference (Full 7-ODE)")
    ax.plot(
        sol_bdf2.t[::50] * 1000,
        sol_bdf2.n[::50],
        "go",
        markersize=4,
        label=f"Custom BDF2 (dt={dt_fine*1e6:.0f} $\\mu$s)",
    )
    ax.plot(
        t_dense * 1000,
        n_pure_prompt,
        "k--",
        linewidth=1.8,
        label="Pure Prompt Asymptotic Model $n_0 e^{(\\rho - \\beta)t / \\Lambda}$",
    )

    ax.set_xlabel("Time $t$ [ms]", fontsize=11)
    ax.set_ylabel("Normalized Power $n(t) / n_0$", fontsize=11)
    ax.set_title(
        f"Experiment 6: Prompt-Critical Power Excursion (+{rho_dollars:.2f} $) — $\\tau_p \\approx 154$ ms",
        fontsize=12,
        fontweight="bold",
    )
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend(loc="upper left", framealpha=0.9)

    plt.tight_layout()
    fig_path = os.path.join(output_dir_fig, "fig6_prompt_critical.png")
    plt.savefig(fig_path, dpi=300)
    plt.close()
    print(f"[Exp 6] Saved figure: {fig_path}")

    return records


if __name__ == "__main__":
    base_results = os.path.join(os.path.dirname(__file__), "..", "results")
    run_experiment(
        output_dir_fig=os.path.join(base_results, "figures"),
        output_dir_tab=os.path.join(base_results, "tables"),
    )
