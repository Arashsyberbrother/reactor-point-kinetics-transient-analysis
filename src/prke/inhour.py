"""
Exact Inhour Equation Solver, Eigenvalue Analysis, and Residue Computation.

For constant reactivity rho < beta:
    rho = omega * Lambda + sum_{i=1}^6 [ omega * beta_i / (omega + lambda_i) ]

This module provides:
1. Robust bracketed Brent root-finding for all 7 roots (guaranteed convergence).
2. Matrix eigenvalue cross-check against the 7x7 system Jacobian.
3. Residue amplitude calculations (A_j) satisfying sum(A_j) == 1.
4. Exact analytical benchmark for the constant step-reactivity case (PRKE linear autonomous system).
"""

from typing import Tuple
import numpy as np
from scipy.optimize import brentq
from prke.constants import NuclearData, U235_THERMAL_KEEPIN


def inhour_function(omega: float, rho: float, nuclear_data: NuclearData) -> float:
    """
    Evaluate Inhour characteristic residual:
        F(omega) = omega * (Lambda + sum_i [beta_i / (omega + lambda_i)]) - rho
    """
    Lambda = nuclear_data.Lambda
    beta_i = nuclear_data.beta_i
    lambda_i = nuclear_data.lambda_i
    return float(omega * (Lambda + np.sum(beta_i / (omega + lambda_i))) - rho)


def inhour_derivative(omega: float, nuclear_data: NuclearData) -> float:
    """
    Evaluate derivative of the Inhour function:
        F'(omega) = Lambda + sum_i [ (beta_i * lambda_i) / (omega + lambda_i)^2 ]
    Note: F'(omega) is strictly positive everywhere omega != -lambda_i.
    """
    Lambda = nuclear_data.Lambda
    beta_i = nuclear_data.beta_i
    lambda_i = nuclear_data.lambda_i
    return float(Lambda + np.sum((beta_i * lambda_i) / ((omega + lambda_i) ** 2)))


def solve_inhour_roots(
    rho: float,
    nuclear_data: NuclearData = U235_THERMAL_KEEPIN,
    tol: float = 1e-12,
) -> np.ndarray:
    """
    Compute all seven real roots of the Inhour equation using bracketed root finding.

    Because F'(omega) > 0 strictly on each open branch between the poles,
    there is exactly one real root in each of the seven intervals:
      - Branch 0: (-lambda_1, +inf)
      - Branch 1: (-lambda_2, -lambda_1)
      - Branch 2: (-lambda_3, -lambda_2)
      - Branch 3: (-lambda_4, -lambda_3)
      - Branch 4: (-lambda_5, -lambda_4)
      - Branch 5: (-lambda_6, -lambda_5)
      - Branch 6: (-inf, -lambda_6)

    Returns:
        1D numpy array of 7 roots sorted in descending order:
        omega_0 > omega_1 > ... > omega_6.
    """
    beta = nuclear_data.beta
    Lambda = nuclear_data.Lambda
    lambda_i = nuclear_data.lambda_i

    if rho >= beta:
        raise ValueError(
            f"solve_inhour_roots is formulated for sub-prompt-critical reactivities (rho < beta = {beta}). "
            f"Got rho = {rho}."
        )

    roots = []
    delta = 1e-8  # Small bracketing margin away from poles

    # --- Root 0: omega_0 in (-lambda_1, infinity) ---
    left_0 = -lambda_i[0] + delta
    # Determine safe right bracket for omega_0
    if rho == 0.0:
        roots.append(0.0)
    else:
        # Initial guess from prompt/delayed balance: omega ~ rho / (Lambda + sum(beta_i/lambda_i))
        # or large enough positive bound
        right_0 = max(10.0, rho / Lambda)
        while inhour_function(right_0, rho, nuclear_data) < 0.0:
            right_0 *= 2.0
        r0 = brentq(inhour_function, left_0, right_0, args=(rho, nuclear_data), xtol=tol)
        roots.append(r0)

    # --- Roots 1 to 5: Inter-pole branches (-lambda_{k+1}, -lambda_k) ---
    # Note: lambda_i is ordered: lambda_0 < lambda_1 < ... < lambda_5
    for k in range(5):
        left_k = -lambda_i[k + 1] + delta
        right_k = -lambda_i[k] - delta
        rk = brentq(inhour_function, left_k, right_k, args=(rho, nuclear_data), xtol=tol)
        roots.append(rk)

    # --- Root 6: Prompt branch (-infinity, -lambda_6) ---
    # Asymptotic prompt root is approximately (rho - beta) / Lambda < -lambda_6
    right_6 = -lambda_i[5] - delta
    left_6 = min(-10.0 * lambda_i[5], (rho - beta) / Lambda * 2.0)
    while inhour_function(left_6, rho, nuclear_data) > 0.0:
        left_6 *= 2.0
    r6 = brentq(inhour_function, left_6, right_6, args=(rho, nuclear_data), xtol=tol)
    roots.append(r6)

    # Return roots sorted in descending order: omega_0 > omega_1 > ... > omega_6
    roots_arr = np.array(roots, dtype=np.float64)
    roots_arr.sort()
    return roots_arr[::-1]


def solve_jacobian_eigenvalues(
    rho: float,
    nuclear_data: NuclearData = U235_THERMAL_KEEPIN,
) -> np.ndarray:
    """
    Compute the seven eigenvalues of the 7x7 system Jacobian matrix A(rho).

    Returns:
        1D array of 7 real eigenvalues sorted in descending order.
    """
    from prke.models import PRKESystem, ConstantReactivity

    sys = PRKESystem(nuclear_data=nuclear_data, reactivity=ConstantReactivity(rho))
    A = sys.jacobian(0.0)
    eigvals = np.linalg.eigvals(A)

    # Verify all eigenvalues are purely real for sub-prompt-critical reactivity
    if np.any(np.abs(eigvals.imag) > 1e-10):
        raise ValueError(f"Encountered unexpected imaginary components in eigenvalues: {eigvals}")

    real_eigs = eigvals.real
    real_eigs.sort()
    return real_eigs[::-1]


def verify_inhour_vs_jacobian(
    rho: float,
    nuclear_data: NuclearData = U235_THERMAL_KEEPIN,
    atol: float = 1e-7,
    rtol: float = 1e-7,
) -> Tuple[bool, np.ndarray, np.ndarray, float]:
    """
    Independently compute roots via Inhour bracketed search and Jacobian eigenvalues,
    cross-checking that both spectra agree within tolerance.

    Returns:
        (is_consistent, inhour_roots, jacobian_eigenvalues, max_discrepancy)
    """
    roots_inhour = solve_inhour_roots(rho, nuclear_data)
    roots_jac = solve_jacobian_eigenvalues(rho, nuclear_data)

    discrepancy = np.max(np.abs(roots_inhour - roots_jac))
    consistent = np.allclose(roots_inhour, roots_jac, atol=atol, rtol=rtol)
    return bool(consistent), roots_inhour, roots_jac, float(discrepancy)


def compute_inhour_residues(
    omega_roots: np.ndarray,
    rho: float,
    nuclear_data: NuclearData = U235_THERMAL_KEEPIN,
) -> np.ndarray:
    """
    Compute expansion residue amplitudes A_j for the exact analytical step response:
        n(t) = n_0 * sum_{j=0}^6 A_j * exp(omega_j * t)

    Formula:
        A_j = P(omega_j) / Q'(omega_j)
    where:
        P(omega) = Lambda + sum_i [ beta_i / (omega + lambda_i) ]
        Q'(omega) = Lambda + sum_i [ (beta_i * lambda_i) / (omega + lambda_i)^2 ]

    Consistency Check:
        sum_{j=0}^6 A_j == 1.0 identically.
    """
    Lambda = nuclear_data.Lambda
    beta_i = nuclear_data.beta_i
    lambda_i = nuclear_data.lambda_i

    amplitudes = np.zeros_like(omega_roots)
    for j, w in enumerate(omega_roots):
        P_w = Lambda + np.sum(beta_i / (w + lambda_i))
        Q_prime_w = Lambda + np.sum((beta_i * lambda_i) / ((w + lambda_i) ** 2))
        amplitudes[j] = P_w / Q_prime_w

    return amplitudes


def analytical_step_response(
    t_array: np.ndarray,
    n0: float,
    rho_step: float,
    nuclear_data: NuclearData = U235_THERMAL_KEEPIN,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute exact analytical benchmark for the constant step-reactivity case (rho_step < beta).

    This closed-form representation is an exact analytical benchmark ONLY for constant-coefficient
    step reactivity under the linear autonomous PRKE assumptions. It does not apply to arbitrary
    time-dependent reactivities or nonlinear feedback cases.

    Returns:
        (n_exact, C_exact) where n_exact is 1D array of length M,
        and C_exact is 2D array of shape (M, 6).
    """
    roots = solve_inhour_roots(rho_step, nuclear_data)
    A = compute_inhour_residues(roots, rho_step, nuclear_data)

    Lambda = nuclear_data.Lambda
    beta_i = nuclear_data.beta_i
    lambda_i = nuclear_data.lambda_i

    # t_array shape: (M,)
    t = np.asarray(t_array, dtype=np.float64)
    # Exponentials shape: (7, M)
    exps = np.exp(np.outer(roots, t))  # roots: (7,), t: (M,) -> (7, M)

    # n(t) = n0 * sum_j A_j * exp(omega_j * t)
    n_exact = n0 * (A @ exps)

    # C_i(t) = (beta_i / Lambda) * n0 * sum_j [ A_j / (omega_j + lambda_i) ] * exp(omega_j * t)
    # Shape of C_exact: (M, 6)
    M = len(t)
    C_exact = np.zeros((M, 6), dtype=np.float64)
    for i in range(6):
        coeff_i = (beta_i[i] / Lambda) * n0 * (A / (roots + lambda_i[i]))
        C_exact[:, i] = coeff_i @ exps

    return n_exact, C_exact
