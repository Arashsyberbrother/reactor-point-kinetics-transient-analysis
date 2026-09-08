"""
Unit tests for the Prompt Jump Approximation (PJA) asymptotic sanity check.
"""

import pytest
import numpy as np
from prke.constants import U235_THERMAL_KEEPIN
from prke.models import PRKESystem, StepReactivity
from prke.solvers import RadauReferenceSolver
from prke.metrics import evaluate_prompt_jump_sanity


class TestPromptJumpAsymptoticSanity:
    """
    Verifies that the full 7-ODE numerical solution approaches the Prompt Jump Approximation
    in the asymptotic singular perturbation limit (Lambda -> 0) after prompt relaxation.
    """

    @pytest.mark.parametrize(
        "rho_dollars, expected_pja_ratio",
        [
            (+0.10, 1.0 / (1.0 - 0.10)),  # 1.1111...
            (+0.20, 1.0 / (1.0 - 0.20)),  # 1.2500
            (+0.50, 1.0 / (1.0 - 0.50)),  # 2.0000
            (-0.10, 1.0 / (1.0 - (-0.10))),  # 0.90909...
            (-0.20, 1.0 / (1.0 - (-0.20))),  # 0.83333...
            (-0.50, 1.0 / (1.0 - (-0.50))),  # 0.66666...
        ],
    )
    def test_pja_asymptotic_agreement_after_prompt_jump(
        self, rho_dollars, expected_pja_ratio
    ):
        """
        After 5 prompt lifetimes (tau_prompt = Lambda / (beta - rho)),
        the full 7-ODE solution must match the asymptotic PJA formula within O(Lambda/beta).
        """
        data = U235_THERMAL_KEEPIN
        rho = rho_dollars * data.beta
        n0 = 1.0

        system = PRKESystem(
            nuclear_data=data,
            reactivity=StepReactivity(rho_step=rho, t_step=0.0),
        )
        y0 = system.initial_state(n0)

        # High-accuracy reference solution
        solver = RadauReferenceSolver(system)
        tau_prompt = data.Lambda / (data.beta - rho)
        t_final = max(0.1, 10.0 * tau_prompt)

        # Generate a dense evaluation grid around the prompt jump
        t_eval = np.linspace(0.0, t_final, 1000)
        sol = solver.solve(t_span=(0.0, t_final), y0=y0, t_eval=t_eval)

        # Perform PJA sanity evaluation
        sanity = evaluate_prompt_jump_sanity(
            t_array=sol.t,
            n_array=sol.n,
            n0=n0,
            rho_step=rho,
            nuclear_data=data,
        )

        n_pja_theoretical = sanity["n_PJA_asymptotic_theoretical"]
        assert np.isclose(n_pja_theoretical, expected_pja_ratio, atol=1e-12)

        # The full numerical solution differs from PJA by O(Lambda / beta) and early precursor drift.
        # Check that discrepancy is small (within 5% across steps up to +$0.50)
        normalized_discrepancy = sanity["normalized_discrepancy"]
        assert normalized_discrepancy < 0.05, (
            f"Numerical solution at prompt relaxation t*={sanity['t_eval_actual (s)']:.5e}s "
            f"drifted too far from asymptotic PJA: {normalized_discrepancy:.4e}"
        )

    def test_pja_rejects_prompt_supercritical(self):
        """PJA formula is singularly undefined or unphysical for rho >= beta ($ >= 1.0)."""
        data = U235_THERMAL_KEEPIN
        system = PRKESystem(nuclear_data=data)

        with pytest.raises(ValueError):
            system.prompt_jump_asymptotic(n0=1.0, rho_step=data.beta)

        with pytest.raises(ValueError):
            system.prompt_jump_asymptotic(n0=1.0, rho_step=data.beta * 1.05)
