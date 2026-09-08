"""
Eigenvalue Spectrum Analysis and Stiff Timescale Diagnostics.

Provides mathematical analysis of the 7-eigenvalue spectrum of the PRKE Jacobian,
quantifying prompt and delayed relaxation timescales without relying on undefined
naive stiffness ratios at critical steady state.
"""

from dataclasses import dataclass
from typing import Dict, Any, Optional
import numpy as np
from prke.constants import NuclearData, U235_THERMAL_KEEPIN
from prke.inhour import solve_inhour_roots, compute_inhour_residues


@dataclass
class SpectrumReport:
    """Detailed summary of the Jacobian eigenvalue spectrum and physical timescales."""
    rho: float
    rho_dollars: float
    roots: np.ndarray             # 7 eigenvalues sorted descending
    periods: np.ndarray           # Periods T_j = 1 / omega_j [s] (inf if omega == 0)
    amplitudes: np.ndarray        # Residue amplitudes A_j
    tau_prompt: float             # Fast prompt timescale 1 / |omega_6| [s]
    tau_slowest_delayed: float    # Slowest precursor relaxation timescale 1 / |omega_1| [s]
    is_critical: bool             # True if rho == 0
    naive_stiffness_ratio: Optional[float]  # None if is_critical, else |omega_6| / |omega_0|


def compute_spectrum(
    rho: float,
    nuclear_data: NuclearData = U235_THERMAL_KEEPIN,
) -> SpectrumReport:
    """
    Perform rigorous eigenvalue spectrum analysis for a constant reactivity state rho.

    Parameters:
        rho: Reactivity [Delta k / k]. Must be sub-prompt-critical (< beta).
        nuclear_data: Nuclear engineering constants container.

    Returns:
        SpectrumReport containing eigenvalues, periods, amplitudes, and timescale metrics.
    """
    beta = nuclear_data.beta
    rho_dollars = rho / beta
    roots = solve_inhour_roots(rho, nuclear_data)
    amplitudes = compute_inhour_residues(roots, rho, nuclear_data)

    # Compute physical periods T_j = 1 / omega_j
    periods = np.zeros_like(roots)
    for j, w in enumerate(roots):
        periods[j] = 1.0 / w if np.abs(w) > 1e-15 else np.inf

    # Prompt relaxation timescale: 1 / |omega_6|
    tau_prompt = float(1.0 / np.abs(roots[6]))

    # Slowest non-zero delayed relaxation timescale: 1 / |omega_1|
    tau_slowest_delayed = float(1.0 / np.abs(roots[1]))

    is_critical = np.isclose(rho, 0.0, atol=1e-15)

    if is_critical:
        # At critical steady state, omega_0 = 0 identically,
        # so max(|omega|)/min(|omega|) is mathematically undefined (division by zero).
        naive_ratio = None
    else:
        # For non-critical states, compare the fastest prompt decay against the dominant asymptotic mode
        naive_ratio = float(np.abs(roots[6]) / np.abs(roots[0]))

    return SpectrumReport(
        rho=float(rho),
        rho_dollars=float(rho_dollars),
        roots=roots,
        periods=periods,
        amplitudes=amplitudes,
        tau_prompt=tau_prompt,
        tau_slowest_delayed=tau_slowest_delayed,
        is_critical=is_critical,
        naive_stiffness_ratio=naive_ratio,
    )


def analyze_timescales(report: SpectrumReport) -> Dict[str, Any]:
    """Return a human-readable dictionary of spectrum diagnostics for reports and tables."""
    return {
        "Reactivity (Delta k / k)": f"{report.rho:.6e}",
        "Reactivity ($)": f"{report.rho_dollars:.4f}",
        "Dominant Eigenvalue omega_0 (s^-1)": f"{report.roots[0]:+.6e}",
        "Prompt Eigenvalue omega_6 (s^-1)": f"{report.roots[6]:+.6e}",
        "Prompt Timescale tau_prompt (s)": f"{report.tau_prompt:.6e}",
        "Slowest Delayed Timescale tau_1 (s)": f"{report.tau_slowest_delayed:.4f}",
        "Sum of Residues (Identity check)": f"{np.sum(report.amplitudes):.12f}",
        "Naive Stiffness Ratio": (
            "UNDEFINED (omega_0 = 0 at criticality)"
            if report.is_critical
            else f"{report.naive_stiffness_ratio:.2e}"
        ),
    }
