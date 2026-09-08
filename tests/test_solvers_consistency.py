"""
Unit tests for solver consistency and cross-method comparisons.
"""

import pytest
import numpy as np
from prke.constants import U235_THERMAL_KEEPIN
from prke.models import PRKESystem, StepReactivity, RampReactivity
from prke.inhour import analytical_step_response
from prke.solvers import (
    ImplicitEulerSolver,
    CrankNicolsonSolver,
    BDF2Solver,
    RadauReferenceSolver,
)
from prke.metrics import compute_linf_error, compute_l2_error


class TestSolversConsistency:
    """Verifies consistency between custom solvers, Radau reference, and exact analytical solution."""

    @pytest.fixture
    def step_system(self):
        data = U235_THERMAL_KEEPIN
        rho = 0.20 * data.beta  # +$0.20 step
        return PRKESystem(
            nuclear_data=data,
            reactivity=StepReactivity(rho_step=rho, t_step=0.0),
        )

    def test_radau_agrees_with_exact_analytical_step_solution(self, step_system):
        """
        Verify that the adaptive Radau IIA reference solver agrees with the
        exact analytical Inhour response to within tight numerical tolerance (1e-6).
        """
        n0 = 1.0
        y0 = step_system.initial_state(n0)
        t_span = (0.0, 5.0)
        t_eval = np.linspace(0.0, 5.0, 501)

        # Radau reference
        solver = RadauReferenceSolver(step_system)
        sol_radau = solver.solve(t_span=t_span, y0=y0, t_eval=t_eval, rtol=1e-10, atol=1e-12)

        # Exact analytical solution via 7 Inhour roots
        rho_val = step_system.reactivity(0.0)
        n_exact, C_exact = analytical_step_response(
            t_array=t_eval,
            n0=n0,
            rho_step=rho_val,
            nuclear_data=step_system.nuclear_data,
        )

        linf_err = compute_linf_error(sol_radau.n, n_exact, scale=n0)
        l2_err = compute_l2_error(sol_radau.n, n_exact, scale=n0)

        assert linf_err < 1e-6, f"Radau diverged from analytical solution: Linf = {linf_err:.3e}"
        assert l2_err < 1e-6

    @pytest.mark.parametrize(
        "solver_cls, dt_test, max_allowed_linf",
        [
            (ImplicitEulerSolver, 1e-4, 5e-3),
            (CrankNicolsonSolver, 1e-4, 1e-4),
            (BDF2Solver, 1e-4, 1e-4),
        ],
    )
    def test_custom_solvers_agree_with_analytical_solution(
        self, step_system, solver_cls, dt_test, max_allowed_linf
    ):
        """Custom implicit solvers must match the exact analytical solution under fine dt."""
        n0 = 1.0
        y0 = step_system.initial_state(n0)
        t_span = (0.0, 1.0)

        solver = solver_cls(step_system)
        sol = solver.solve(t_span=t_span, y0=y0, dt=dt_test)

        rho_val = step_system.reactivity(0.0)
        n_exact, _ = analytical_step_response(
            t_array=sol.t,
            n0=n0,
            rho_step=rho_val,
            nuclear_data=step_system.nuclear_data,
        )

        linf_err = compute_linf_error(sol.n, n_exact, scale=n0)
        assert linf_err < max_allowed_linf, (
            f"Solver {sol.solver_name} Linf error {linf_err:.3e} exceeded {max_allowed_linf}"
        )

    def test_ramp_transient_cross_solver_agreement(self):
        """
        Under a continuous reactivity ramp, BDF2 and Radau must agree closely.
        Ramp: rho(t) = 0.05 * beta * t for t in [0, 5 s].
        """
        data = U235_THERMAL_KEEPIN
        gamma = 0.05 * data.beta  # 5 cents per second
        ramp_sys = PRKESystem(
            nuclear_data=data,
            reactivity=RampReactivity(gamma=gamma, t_start=0.0),
        )
        n0 = 1.0
        y0 = ramp_sys.initial_state(n0)
        t_span = (0.0, 5.0)

        # Radau reference
        radau_solver = RadauReferenceSolver(ramp_sys)
        # BDF2 solver
        dt = 5e-4
        t_eval = np.arange(0.0, 5.0 + dt, dt)
        sol_radau = radau_solver.solve(t_span=t_span, y0=y0, t_eval=t_eval, rtol=1e-10, atol=1e-12)

        bdf2_solver = BDF2Solver(ramp_sys)
        sol_bdf2 = bdf2_solver.solve(t_span=t_span, y0=y0, dt=dt)

        linf_err = compute_linf_error(sol_bdf2.n, sol_radau.n, scale=n0)
        assert linf_err < 1e-4, f"BDF2 and Radau diverged on ramp transient: Linf = {linf_err:.3e}"
