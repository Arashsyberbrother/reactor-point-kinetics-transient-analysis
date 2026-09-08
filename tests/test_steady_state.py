"""
Unit tests for steady-state equilibrium preservation (null transients).
"""

import pytest
import numpy as np
from prke.constants import U235_THERMAL_KEEPIN
from prke.models import PRKESystem, ConstantReactivity
from prke.solvers import (
    ImplicitEulerSolver,
    CrankNicolsonSolver,
    BDF2Solver,
    RadauReferenceSolver,
)


class TestSteadyStateEquilibrium:
    """Verifies that an initially critical equilibrium state is perfectly preserved over time."""

    @pytest.fixture
    def critical_system(self):
        return PRKESystem(
            nuclear_data=U235_THERMAL_KEEPIN,
            reactivity=ConstantReactivity(0.0),
            source=0.0,
        )

    def test_derivative_is_zero_at_critical_equilibrium(self, critical_system):
        """At secular equilibrium with rho=0, all 7 ODE derivatives must vanish within machine precision."""
        n0 = 1.0e8  # 100 MW equivalent or arbitrary power
        y0 = critical_system.initial_state(n0)
        dydt = critical_system.rhs(0.0, y0)

        # Normalize by n0 to check relative equilibrium preservation across all equations
        assert np.allclose(dydt / n0, 0.0, atol=1e-12)

    @pytest.mark.parametrize(
        "solver_cls",
        [
            ImplicitEulerSolver,
            CrankNicolsonSolver,
            BDF2Solver,
            RadauReferenceSolver,
        ],
    )
    def test_null_transient_preservation(self, critical_system, solver_cls):
        """Integrating a zero-reactivity critical core must preserve n(t) = n0 to within 1e-12."""
        n0 = 1.0
        y0 = critical_system.initial_state(n0)
        solver = solver_cls(critical_system)

        # 1000 s integration as required by scientific specification
        sol = solver.solve(t_span=(0.0, 1000.0), y0=y0, dt=0.05)

        assert sol.success
        rel_power_error = np.max(np.abs(sol.n - n0)) / n0
        assert rel_power_error < 1e-12, f"Solver {sol.solver_name} failed null transient test: {rel_power_error}"

        # Also check precursor concentrations remain constant
        C0 = y0[1:7]
        for i in range(6):
            rel_C_err = np.max(np.abs(sol.C[:, i] - C0[i])) / C0[i]
            assert rel_C_err < 1e-12, f"Solver {sol.solver_name} precursor {i+1} drifted: {rel_C_err}"

    def test_subcritical_source_driven_equilibrium(self):
        """Verify subcritical equilibrium with source: S0 = -(rho0 / Lambda) * n0."""
        n0 = 5.0e7
        rho0 = -0.0020  # -200 pcm
        data = U235_THERMAL_KEEPIN
        S0 = -(rho0 / data.Lambda) * n0

        subcritical_sys = PRKESystem(
            nuclear_data=data,
            reactivity=ConstantReactivity(rho0),
            source=S0,
        )
        y0 = subcritical_sys.initial_state(n0)
        dydt = subcritical_sys.rhs(0.0, y0)

        # Normalized derivatives must vanish identically within machine precision
        assert np.allclose(dydt / n0, 0.0, atol=1e-12)

        # Integrate for 20 seconds using Radau reference
        solver = RadauReferenceSolver(subcritical_sys)
        sol = solver.solve(t_span=(0.0, 20.0), y0=y0)
        assert np.max(np.abs(sol.n - n0)) / n0 < 1e-10
