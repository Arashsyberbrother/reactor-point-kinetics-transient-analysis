"""
Unit tests for the Inhour equation solver, eigenvalue spectrum, and residue amplitudes.
"""

import pytest
import numpy as np
from prke.constants import U235_THERMAL_KEEPIN
from prke.inhour import (
    solve_inhour_roots,
    solve_jacobian_eigenvalues,
    verify_inhour_vs_jacobian,
    compute_inhour_residues,
    inhour_function,
)


class TestInhourSolver:
    """Rigorous verification of Inhour roots, matrix eigenvalues, and residue amplitudes."""

    @pytest.mark.parametrize(
        "rho_dollars",
        [
            -5.00,  # Reactor scram
            -1.00,  # Negative 1 dollar
            -0.20,  # Negative 20 cents
            -0.05,  # Negative 5 cents
            0.0,    # Critical steady-state
            +0.05,  # Positive 5 cents
            +0.20,  # Positive 20 cents
            +0.50,  # Positive 50 cents
            +0.80,  # Sub-prompt critical 80 cents
        ],
    )
    def test_inhour_roots_satisfy_characteristic_equation(self, rho_dollars):
        """Every computed root omega_j must satisfy F(omega_j) = 0 within tight tolerance."""
        data = U235_THERMAL_KEEPIN
        rho = rho_dollars * data.beta
        roots = solve_inhour_roots(rho, data)

        assert len(roots) == 7
        # Verify roots are in descending order
        assert np.all(np.diff(roots) < 0.0)

        for w in roots:
            residual = inhour_function(w, rho, data)
            assert np.abs(residual) < 1e-10, f"Root {w} residual too high: {residual}"

    @pytest.mark.parametrize(
        "rho_dollars",
        [-2.00, -0.20, 0.0, +0.20, +0.50],
    )
    def test_inhour_roots_agree_with_jacobian_eigenvalues(self, rho_dollars):
        """
        Cross-check Inhour roots against the eigenvalues of the 7x7 Jacobian matrix.
        Both independently derived mathematical formulations must agree within 1e-7.
        """
        data = U235_THERMAL_KEEPIN
        rho = rho_dollars * data.beta

        consistent, roots_inhour, roots_jac, max_diff = verify_inhour_vs_jacobian(
            rho=rho,
            nuclear_data=data,
            atol=1e-7,
            rtol=1e-7,
        )

        assert consistent, f"Inhour roots and Jacobian eigenvalues diverged! Max diff = {max_diff:.3e}"
        assert max_diff < 1e-7

    @pytest.mark.parametrize(
        "rho_dollars",
        [-5.00, -1.00, -0.20, 0.0, +0.20, +0.50],
    )
    def test_residue_amplitudes_sum_to_unity(self, rho_dollars):
        """
        The analytical residue amplitudes A_j must satisfy the identity:
            sum_{j=0}^6 A_j == 1.0
        to within numerical tolerance (1e-11).
        """
        data = U235_THERMAL_KEEPIN
        rho = rho_dollars * data.beta
        roots = solve_inhour_roots(rho, data)
        amplitudes = compute_inhour_residues(roots, rho, data)

        amp_sum = float(np.sum(amplitudes))
        assert np.isclose(amp_sum, 1.0, atol=1e-11), f"Sum of residues {amp_sum} != 1.0"

    def test_criticality_root_is_identically_zero(self):
        """At rho = 0, dominant eigenvalue omega_0 must be identically 0."""
        data = U235_THERMAL_KEEPIN
        roots = solve_inhour_roots(0.0, data)
        assert roots[0] == 0.0
