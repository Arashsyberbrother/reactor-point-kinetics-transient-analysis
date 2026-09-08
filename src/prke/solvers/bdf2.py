"""
Custom 2nd-Order Backward Differentiation Formula (BDF2) Solver for PRKE.

Mathematical Formulation:
    (3 * y^{m+1} - 4 * y^m + y^{m-1}) / (2 * dt) = A^{m+1} * y^{m+1} + s^{m+1}
    ==> (3 * I - 2 * dt * A^{m+1}) * y^{m+1} = 4 * y^m - y^{m-1} + 2 * dt * s^{m+1}

Startup Procedure:
    Because BDF2 is a two-step multistep method, it requires y^{-1} or an initial step.
    The first step (y^0 -> y^1) is performed using an implicit Backward Euler step at dt:
        (I - dt * A^1) * y^1 = y^0 + dt * s^1

Numerical Characteristics:
    - Order of Accuracy: Second-order, O(dt^2)
    - Stability Classification: A-stable (stability domain contains the entire open left
      half-plane C^-; stability boundary crosses the imaginary axis at +/- i * sqrt(3)).
    - Important Classification Notice: Standard multistep BDF2 is A-stable, but is
      NOT labeled L-stable under standard rigorous numerical analysis classification.
    - Role: Custom second-order implicit solver with stable damping.
"""

from typing import Tuple, Optional
import numpy as np
from scipy.linalg import solve
from prke.models import PRKESystem
from prke.solvers.base import BasePRKESolver, PRKESolution


class BDF2Solver(BasePRKESolver):
    """
    Fixed-step BDF2 solver for the 7-ODE PRKE system with Backward Euler startup.
    """

    def __init__(self, system: PRKESystem):
        super().__init__(system)

    def solve(
        self,
        t_span: Tuple[float, float],
        y0: np.ndarray,
        dt: float = 1e-3,
        **kwargs,
    ) -> PRKESolution:
        """
        Integrate PRKE using fixed-step BDF2 with Backward Euler startup.

        Parameters:
            t_span: (t_start, t_end) [s]
            y0: Initial state vector of length 7 [n0, C1, ..., C6]
            dt: Uniform timestep [s]
        """
        t0, tf = float(t_span[0]), float(t_span[1])
        if tf <= t0:
            raise ValueError(f"Final time tf={tf} must be strictly greater than t0={t0}.")
        if dt <= 0.0:
            raise ValueError(f"Timestep dt={dt} must be strictly positive.")

        num_steps = int(np.round((tf - t0) / dt))
        if num_steps < 2:
            raise ValueError(f"BDF2 requires at least 2 timesteps. Got num_steps={num_steps}.")

        t_array = np.linspace(t0, tf, num_steps + 1)
        actual_dt = t_array[1] - t_array[0]

        y_history = np.zeros((num_steps + 1, 7), dtype=np.float64)
        y_history[0] = np.asarray(y0, dtype=np.float64)

        I7 = np.eye(7, dtype=np.float64)

        # ----------------------------------------------------------------------
        # Startup Step 1 (m = 0 -> 1): Implicit Euler at actual_dt
        # ----------------------------------------------------------------------
        t1 = t_array[1]
        A1 = self.system.jacobian(t1)
        s1 = np.zeros(7, dtype=np.float64)
        s1[0] = self.system.get_source(t1)

        M_startup = I7 - actual_dt * A1
        rhs_startup = y_history[0] + actual_dt * s1
        y_history[1] = solve(M_startup, rhs_startup, assume_a="gen")

        # ----------------------------------------------------------------------
        # Multistep BDF2 Loop (m = 1 to num_steps - 1)
        # ----------------------------------------------------------------------
        two_dt = 2.0 * actual_dt
        three_I7 = 3.0 * I7

        for m in range(1, num_steps):
            t_next = t_array[m + 1]
            A_next = self.system.jacobian(t_next)
            s_next = np.zeros(7, dtype=np.float64)
            s_next[0] = self.system.get_source(t_next)

            # LHS: (3 * I - 2 * dt * A^{m+1})
            M = three_I7 - two_dt * A_next

            # RHS: 4 * y^m - y^{m-1} + 2 * dt * s^{m+1}
            rhs = 4.0 * y_history[m] - y_history[m - 1] + two_dt * s_next

            # Solve linear system
            y_next = solve(M, rhs, assume_a="gen")
            y_history[m + 1] = y_next

        return PRKESolution(
            t=t_array,
            y=y_history,
            solver_name="BDF2 (2nd-order multistep, A-stable, not L-stable)",
            success=True,
            dt=actual_dt,
        )
