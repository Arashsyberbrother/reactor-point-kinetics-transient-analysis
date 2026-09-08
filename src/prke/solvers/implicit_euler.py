"""
Custom Implicit Euler (Backward Euler) Solver for PRKE.

Mathematical Formulation:
    (I - dt * A^{m+1}) * y^{m+1} = y^m + dt * s^{m+1}

Numerical Characteristics:
    - Order of Accuracy: First-order, O(dt)
    - Stability Classification: A-stable and L-stable (|R(-inf)| = 0)
    - Damping: Strong monotonic damping of high-frequency stiff modes.
    - Role: Robust baseline solver; primary 1st-order convergence reference.
"""

from typing import Tuple, Optional
import numpy as np
from scipy.linalg import solve
from prke.models import PRKESystem
from prke.solvers.base import BasePRKESolver, PRKESolution


class ImplicitEulerSolver(BasePRKESolver):
    """
    Fixed-step Implicit Euler (Backward Euler) solver for the 7-ODE PRKE system.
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
        Integrate PRKE using fixed-step Backward Euler.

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
        t_array = np.linspace(t0, tf, num_steps + 1)
        actual_dt = t_array[1] - t_array[0]

        y_history = np.zeros((num_steps + 1, 7), dtype=np.float64)
        y_history[0] = np.asarray(y0, dtype=np.float64)

        I7 = np.eye(7, dtype=np.float64)

        for m in range(num_steps):
            t_next = t_array[m + 1]
            A_next = self.system.jacobian(t_next)
            s_next = np.zeros(7, dtype=np.float64)
            s_next[0] = self.system.get_source(t_next)

            # Linear system matrix: M = (I - dt * A^{m+1})
            M = I7 - actual_dt * A_next
            # Right-hand side: rhs = y^m + dt * s^{m+1}
            rhs = y_history[m] + actual_dt * s_next

            # Solve linear system M * y^{m+1} = rhs
            y_next = solve(M, rhs, assume_a="gen")
            y_history[m + 1] = y_next

        return PRKESolution(
            t=t_array,
            y=y_history,
            solver_name="Implicit Euler (Backward Euler, 1st-order, L-stable)",
            success=True,
            dt=actual_dt,
        )
