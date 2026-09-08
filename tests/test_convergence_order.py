"""
Unit tests for numerical convergence order of accuracy.

Verifies that:
- Backward Euler exhibits 1st-order temporal convergence (p ~ 1.0).
- Crank-Nicolson exhibits 2nd-order temporal convergence (p ~ 2.0).
- BDF2 exhibits 2nd-order temporal convergence (p ~ 2.0).
"""

import pytest
import numpy as np
from prke.constants import U235_THERMAL_KEEPIN
from prke.models import PRKESystem, ConstantReactivity
from prke.inhour import analytical_step_response
from prke.solvers import (
    ImplicitEulerSolver,
    CrankNicolsonSolver,
    BDF2Solver,
)
from prke.metrics import compute_linf_error, compute_observed_order


class TestConvergenceOrder:
    """Verifies empirical convergence rates of custom implicit time integrators."""

    @pytest.fixture
    def test_transient_setup(self):
        """Constant reactivity transient rho = +0.10 * beta over t in [0, 0.5 s]."""
        data = U235_THERMAL_KEEPIN
        rho = 0.10 * data.beta
        system = PRKESystem(
            nuclear_data=data,
            reactivity=ConstantReactivity(rho),
        )
        n0 = 1.0
        y0 = system.initial_state(n0)
        t_final = 0.5
        return system, n0, y0, t_final, rho

    def test_implicit_euler_first_order_convergence(self, test_transient_setup):
        """Implicit Euler must achieve first-order convergence p in [0.95, 1.05]."""
        system, n0, y0, t_final, rho = test_transient_setup
        solver = ImplicitEulerSolver(system)

        # Sequence of refined timesteps
        dts = np.array([2e-4, 1e-4, 5e-5, 2.5e-5])
        errors = []

        for dt in dts:
            sol = solver.solve(t_span=(0.0, t_final), y0=y0, dt=dt)
            # Evaluate error against exact analytical solution at t_final
            n_exact, _ = analytical_step_response(
                t_array=np.array([t_final]),
                n0=n0,
                rho_step=rho,
                nuclear_data=system.nuclear_data,
            )
            err = np.abs(sol.n[-1] - n_exact[-1]) / n0
            errors.append(err)

        errors_arr = np.array(errors)
        mean_p, pairwise_p = compute_observed_order(errors_arr, dts)

        # Asymptotic order must be close to 1.0
        assert 0.95 <= mean_p <= 1.05, (
            f"Implicit Euler order {mean_p:.3f} outside expected [0.95, 1.05]. "
            f"Pairwise orders: {pairwise_p}"
        )

    def test_crank_nicolson_second_order_convergence(self, test_transient_setup):
        """Crank-Nicolson must achieve second-order convergence p in [1.90, 2.10]."""
        system, n0, y0, t_final, rho = test_transient_setup
        solver = CrankNicolsonSolver(system)

        dts = np.array([2e-3, 1e-3, 5e-4, 2.5e-4])
        errors = []

        for dt in dts:
            sol = solver.solve(t_span=(0.0, t_final), y0=y0, dt=dt)
            n_exact, _ = analytical_step_response(
                t_array=np.array([t_final]),
                n0=n0,
                rho_step=rho,
                nuclear_data=system.nuclear_data,
            )
            err = np.abs(sol.n[-1] - n_exact[-1]) / n0
            errors.append(err)

        errors_arr = np.array(errors)
        mean_p, pairwise_p = compute_observed_order(errors_arr, dts)

        # Asymptotic order must be close to 2.0
        assert 1.90 <= mean_p <= 2.10, (
            f"Crank-Nicolson order {mean_p:.3f} outside expected [1.90, 2.10]. "
            f"Pairwise orders: {pairwise_p}"
        )

    def test_bdf2_second_order_convergence(self, test_transient_setup):
        """BDF2 must achieve second-order convergence p in [1.90, 2.10]."""
        system, n0, y0, t_final, rho = test_transient_setup
        solver = BDF2Solver(system)

        dts = np.array([2e-3, 1e-3, 5e-4, 2.5e-4])
        errors = []

        for dt in dts:
            sol = solver.solve(t_span=(0.0, t_final), y0=y0, dt=dt)
            n_exact, _ = analytical_step_response(
                t_array=np.array([t_final]),
                n0=n0,
                rho_step=rho,
                nuclear_data=system.nuclear_data,
            )
            err = np.abs(sol.n[-1] - n_exact[-1]) / n0
            errors.append(err)

        errors_arr = np.array(errors)
        mean_p, pairwise_p = compute_observed_order(errors_arr, dts)

        # Asymptotic order must be close to 2.0
        assert 1.90 <= mean_p <= 2.10, (
            f"BDF2 order {mean_p:.3f} outside expected [1.90, 2.10]. "
            f"Pairwise orders: {pairwise_p}"
        )
