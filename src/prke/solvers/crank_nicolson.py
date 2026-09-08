"""
Custom Crank-Nicolson (Trapezoidal Rule) Solver for PRKE.

Mathematical Formulation:
    (I - 0.5 * dt * A^{m+1}) * y^{m+1} = (I + 0.5 * dt * A^m) * y^m + 0.5 * dt * (s^m + s^{m+1})

Numerical Characteristics:
    - Order of Accuracy: Second-order, O(dt^2)
    - Stability Classification: A-stable, but NOT L-stable (|R(-inf)| = 1).
    - Stiff Mode Damping: Does NOT strongly damp high-frequency stiff modes.
      When dt >> tau_prompt on abrupt reactivity steps, high-frequency prompt modes
      pass undamped through the stability function and can produce numerical ringing.
    - Role: Demonstration of 2nd-order convergence and oscillation behavior under stiffness.
"""

from typing import Tuple, Optional
import numpy as np
from scipy.linalg import solve
from prke.models import PRKESystem
from prke.solvers.base import BasePRKESolver, PRKESolution


class CrankNicolsonSolver(BasePRKESolver):
    """
    Fixed-step Crank-Nicolson (Trapezoidal) solver for the 7-ODE PRKE system.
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
        Integrate PRKE using fixed-step Crank-Nicolson.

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
        half_dt = 0.5 * actual_dt

        # Precompute initial A and source
        A_curr = self.system.jacobian(t_array[0])
        s_curr = np.zeros(7, dtype=np.float64)
        s_curr[0] = self.system.get_source(t_array[0])

        for m in range(num_steps):
            t_next = t_array[m + 1]
            A_next = self.system.jacobian(t_next)
            s_next = np.zeros(7, dtype=np.float64)
            s_next[0] = self.system.get_source(t_next)

            # LHS matrix: M = (I - 0.5 * dt * A^{m+1})
            M = I7 - half_dt * A_next
            # RHS: (I + 0.5 * dt * A^m) * y^m + 0.5 * dt * (s^m + s^{m+1})
            rhs = (I7 + half_dt * A_curr) @ y_history[m] + half_dt * (s_curr + s_next)

            # Solve linear system
            y_next = solve(M, rhs, assume_a="gen")
            y_history[m + 1] = y_next

            # Advance current variables
            A_curr = A_next
            s_curr = s_next

        return PRKESolution(
            t=t_array,
            y=y_history,
            solver_name="Crank-Nicolson (Trapezoidal, 2nd-order, A-stable, not L-stable)",
            success=True,
            dt=actual_dt,
        )
