"""
Quantitative Verification Metrics and Error Evaluation.

Provides standardized calculations for:
- L_infinity and L_2 relative error norms
- Empirical observed order of temporal convergence
- Prompt Jump Approximation (PJA) asymptotic sanity evaluation
"""

from typing import Tuple, Dict, Any
import numpy as np
from prke.constants import NuclearData, U235_THERMAL_KEEPIN


def compute_linf_error(
    y_num: np.ndarray,
    y_ref: np.ndarray,
    scale: float = 1.0,
) -> float:
    """
    Compute normalized L_infinity (max-norm) error:
        ||e||_inf = max_m | y_num[m] - y_ref[m] | / scale
    """
    diff = np.abs(y_num - y_ref)
    return float(np.max(diff) / scale)


def compute_l2_error(
    y_num: np.ndarray,
    y_ref: np.ndarray,
    scale: float = 1.0,
) -> float:
    """
    Compute normalized root-mean-square L_2 error:
        ||e||_2 = sqrt( (1 / M) * sum_m | y_num[m] - y_ref[m] |^2 ) / scale
    """
    diff = (y_num - y_ref) / scale
    return float(np.sqrt(np.mean(diff ** 2)))


def compute_observed_order(
    errors: np.ndarray,
    dts: np.ndarray,
) -> Tuple[float, np.ndarray]:
    """
    Compute empirical observed convergence order p across a sequence of refined timesteps.

    Parameters:
        errors: 1D array of error norms (L_inf or L_2).
        dts: 1D array of timesteps (must be strictly decreasing).

    Returns:
        (mean_order, pairwise_orders)
    """
    errors = np.asarray(errors, dtype=np.float64)
    dts = np.asarray(dts, dtype=np.float64)

    if len(errors) < 2:
        raise ValueError("At least 2 error evaluations required to compute convergence order.")

    pairwise_orders = []
    for k in range(len(errors) - 1):
        order = np.log(errors[k] / errors[k + 1]) / np.log(dts[k] / dts[k + 1])
        pairwise_orders.append(order)

    pairwise_orders_arr = np.array(pairwise_orders, dtype=np.float64)
    return float(np.mean(pairwise_orders_arr)), pairwise_orders_arr


def evaluate_prompt_jump_sanity(
    t_array: np.ndarray,
    n_array: np.ndarray,
    n0: float,
    rho_step: float,
    nuclear_data: NuclearData = U235_THERMAL_KEEPIN,
) -> Dict[str, Any]:
    """
    Perform asymptotic physical sanity check comparing the full 7-ODE numerical solution
    against the Prompt Jump Approximation (PJA) singular perturbation limit (Lambda -> 0).

    Theoretical asymptotic limit:
        n_PJA = n0 * beta / (beta - rho_step) = n0 / (1 - $)

    Evaluated at t* ~ 5 * tau_prompt = 5 * Lambda / (beta - rho_step), where the fast
    prompt transient has settled but slow precursor decay has not yet advanced significantly.
    """
    beta = nuclear_data.beta
    Lambda = nuclear_data.Lambda
    if rho_step >= beta:
        raise ValueError(f"PJA only defined for rho < beta. Got rho={rho_step}, beta={beta}.")

    n_pja_theoretical = n0 * (beta / (beta - rho_step))
    tau_prompt = Lambda / (beta - rho_step)
    t_eval = 5.0 * tau_prompt

    # Find closest time index in t_array
    idx = int(np.argmin(np.abs(t_array - t_eval)))
    t_actual = float(t_array[idx])
    n_numerical = float(n_array[idx])

    rel_discrepancy = float(np.abs(n_numerical - n_pja_theoretical) / n0)

    return {
        "tau_prompt (s)": tau_prompt,
        "t_eval_target (s)": t_eval,
        "t_eval_actual (s)": t_actual,
        "n0": n0,
        "n_PJA_asymptotic_theoretical": n_pja_theoretical,
        "n_numerical_at_t_eval": n_numerical,
        "absolute_difference": abs(n_numerical - n_pja_theoretical),
        "normalized_discrepancy": rel_discrepancy,
        "note": "PJA is an asymptotic sanity check (Lambda -> 0), not an exact analytical solution.",
    }


def save_records_to_csv(records: list, filepath: str) -> None:
    """Save a list of dictionaries to a CSV file using standard library csv."""
    import csv

    if not records:
        return
    headers = list(records[0].keys())
    with open(filepath, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerows(records)


def records_to_markdown(records: list) -> str:
    """Format a list of dictionaries as a GitHub-flavored Markdown table."""
    if not records:
        return ""
    headers = list(records[0].keys())
    header_row = "| " + " | ".join(headers) + " |"
    sep_row = "| " + " | ".join(["---"] * len(headers)) + " |"
    data_rows = []
    for r in records:
        row_str = "| " + " | ".join(str(r.get(h, "")) for h in headers) + " |"
        data_rows.append(row_str)
    return "\n".join([header_row, sep_row] + data_rows)
