"""
Master Experiment Runner for Reactor Point Kinetics & Transient Analysis.

Executes all 8 core computational experiments sequentially, records execution
wall-clock runtimes, populates results/figures/ and results/tables/, and generates
an execution summary.
"""

import os
import sys
import time

# Ensure src is in python search path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from experiments import exp1_steady_state
from experiments import exp2_positive_step
from experiments import exp3_negative_step
from experiments import exp4_scram_transient
from experiments import exp5_reactivity_ramp
from experiments import exp6_prompt_critical
from experiments import convergence_study
from experiments import sensitivity_analysis


def main():
    print("=" * 80)
    print("REACTOR POINT KINETICS & TRANSIENT ANALYSIS: MASTER EXPERIMENT RUNNER")
    print("=" * 80)

    fig_dir = os.path.join(PROJECT_ROOT, "results", "figures")
    tab_dir = os.path.join(PROJECT_ROOT, "results", "tables")
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(tab_dir, exist_ok=True)

    experiments = [
        ("Experiment 1: Critical Steady State (1000s Null Transient)", exp1_steady_state.run_experiment),
        ("Experiment 2: Positive Step Reactivity Insertion (+$0.20)", exp2_positive_step.run_experiment),
        ("Experiment 3: Negative Step Reactivity Insertion (-$0.20)", exp3_negative_step.run_experiment),
        ("Experiment 4: Reactor Scram Shutdown Transient (-$5.00)", exp4_scram_transient.run_experiment),
        ("Experiment 5: Continuous Reactivity Ramp (+0.05 $/s)", exp5_reactivity_ramp.run_experiment),
        ("Experiment 6: Prompt-Critical Excursion (+$1.05, tau_prompt ~ 154 ms)", exp6_prompt_critical.run_experiment),
        ("Convergence Study & Crank-Nicolson Ringing Analysis", convergence_study.run_experiment),
        ("Parametric Sensitivity Analysis (Lambda, 6G vs 1G, Ramp Rates)", sensitivity_analysis.run_experiment),
    ]

    summary_records = []
    total_start_time = time.time()

    for idx, (title, run_fn) in enumerate(experiments, 1):
        print(f"\n[{idx}/{len(experiments)}] Running {title}...")
        t0 = time.time()
        try:
            df_result = run_fn(output_dir_fig=fig_dir, output_dir_tab=tab_dir)
            elapsed = time.time() - t0
            print(f"--> Completed in {elapsed:.2f} s")
            summary_records.append({
                "Index": idx,
                "Experiment": title,
                "Status": "SUCCESS",
                "Runtime (s)": round(elapsed, 3),
            })
        except Exception as e:
            elapsed = time.time() - t0
            print(f"--> FAILED with error: {e}")
            summary_records.append({
                "Index": idx,
                "Experiment": title,
                "Status": f"FAILED: {e}",
                "Runtime (s)": round(elapsed, 3),
            })

    total_elapsed = time.time() - total_start_time
    print("\n" + "=" * 80)
    print("MASTER RUN SUMMARY")
    print("=" * 80)
    for rec in summary_records:
        print(f"[{rec['Index']}] {rec['Experiment']}: {rec['Status']} ({rec['Runtime (s)']} s)")
    print(f"\nTotal Wall-Clock Runtime: {total_elapsed:.2f} s")
    print(f"Figures written to: {fig_dir}")
    print(f"Tables written to: {tab_dir}")
    print("=" * 80)


if __name__ == "__main__":
    main()
