"""
Adaptive Stiff Reference Solver using SciPy Radau IIA with Analytical Jacobian.

Mathematical Characteristics:
    - Method: 5th-order Implicit Runge-Kutta (Radau IIA 3-stage)
    - Stability Classification: A-stable and L-stable
    - Step Control: Adaptive local error control
    - Analytical Jacobian: J(t, y) = A(t) supplied directly to avoid finite-difference overhead
    - Note on Verification: This solver serves as a high-accuracy numerical benchmark,
      NOT automatically an exact analytical solution. Where an exact mathematical
      solution is available (e.g. constant reactivity step), Radau is independently verified.
"""

from typing import Tuple, Optional
import numpy as np
from scipy.integrate import solve_ivp
from prke.models import PRKESystem
from prke.solvers.base import BasePRKESolver, PRKESolution


class RadauReferenceSolver(BasePRKESolver):
    """
    High-accuracy adaptive stiff reference solver wrapping scipy.integrate.solve_ivp
    with the 5th-order Radau IIA method and exact analytical Jacobian.
    """

    def __init__(self, system: PRKESystem):
        super().__init__(system)

    def solve(
        self,
        t_span: Tuple[float, float],
        y0: np.ndarray,
        t_eval: Optional[np.ndarray] = None,
        rtol: float = 1e-10,
        atol: float = 1e-12,
        max_step: float = np.inf,
        **kwargs,
    ) -> PRKESolution:
        """
        Integrate PRKE using adaptive Radau IIA with exact analytical Jacobian.

        Parameters:
            t_span: (t_start, t_end) [s]
            y0: Initial state vector of length 7 [n0, C1, ..., C6]
            t_eval: Optional explicit time points to record solution
            rtol: Relative tolerance
            atol: Absolute tolerance
            max_step: Maximum allowed step size
        """
        t0, tf = float(t_span[0]), float(t_span[1])
        y0_arr = np.asarray(y0, dtype=np.float64)

        def fun(t, y):
            return self.system.rhs(t, y)

        def jac(t, y):
            return self.system.jacobian(t, y)

        sol = solve_ivp(
            fun=fun,
            t_span=(t0, tf),
            y0=y0_arr,
            method="Radau",
            t_eval=t_eval,
            jac=jac,
            rtol=rtol,
            atol=atol,
            max_step=max_step,
            vectorized=False,
        )

        if not sol.success:
            raise RuntimeError(f"Radau IIA integration failed: {sol.message}")

        # sol.y has shape (7, M), transpose to (M, 7)
        y_out = sol.y.T

        return PRKESolution(
            t=sol.t,
            y=y_out,
            solver_name="Radau IIA (5th-order adaptive IRK, A-stable, L-stable reference)",
            success=sol.success,
            message=sol.message,
            dt=None,
        )
