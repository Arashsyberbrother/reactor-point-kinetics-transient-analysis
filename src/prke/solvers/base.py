"""
Base Solver Interface and Solution Data Container for PRKE.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Tuple, Optional
import numpy as np
from prke.models import PRKESystem


@dataclass
class PRKESolution:
    """
    Standardized result container for PRKE numerical integration.

    Attributes:
        t: 1D numpy array of time coordinates [s].
        y: 2D numpy array of state trajectories of shape (M, 7).
        solver_name: Descriptive name of the time integration method.
        success: Boolean flag indicating if integration succeeded.
        message: Diagnostic string or status description.
        dt: Fixed timestep [s], or None if adaptive.
    """
    t: np.ndarray
    y: np.ndarray
    solver_name: str
    success: bool
    message: str = "Integration completed successfully."
    dt: Optional[float] = None

    @property
    def n(self) -> np.ndarray:
        """Neutron population trajectory n(t), shape (M,)."""
        return self.y[:, 0]

    @property
    def C(self) -> np.ndarray:
        """Precursor concentrations C_i(t), shape (M, 6)."""
        return self.y[:, 1:7]

    @property
    def normalized_power(self) -> np.ndarray:
        """Normalized power p(t) = n(t) / n(0)."""
        n0 = self.y[0, 0]
        return self.y[:, 0] / n0 if n0 != 0 else self.y[:, 0]


class BasePRKESolver(ABC):
    """Abstract base class for PRKE numerical solvers."""

    def __init__(self, system: PRKESystem):
        self.system = system

    @abstractmethod
    def solve(
        self,
        t_span: Tuple[float, float],
        y0: np.ndarray,
        **kwargs,
    ) -> PRKESolution:
        """
        Integrate the PRKE system over t_span = (t_0, t_final).

        Parameters:
            t_span: Tuple of (t_start, t_end) in seconds.
            y0: 1D array of 7 initial conditions [n0, C1_0, ..., C6_0].
            **kwargs: Solver-specific options (e.g., dt, rtol, atol).
        """
        pass
