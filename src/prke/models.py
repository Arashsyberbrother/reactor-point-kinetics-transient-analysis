"""
Point Reactor Kinetics Equation (PRKE) System and Reactivity Models.

Implements the 7-ODE system:
    dn/dt  = [(rho(t) - beta) / Lambda] * n(t) + sum_{i=1}^6 lambda_i * C_i(t) + S(t)
    dCi/dt = (beta_i / Lambda) * n(t) - lambda_i * C_i(t),   i = 1, ..., 6
"""

from abc import ABC, abstractmethod
from typing import Callable, Optional, Union
import numpy as np
from prke.constants import NuclearData, U235_THERMAL_KEEPIN


class ReactivityModel(ABC):
    """Abstract base class for time-dependent reactivity profiles rho(t)."""

    @abstractmethod
    def __call__(self, t: float) -> float:
        """Evaluate reactivity rho [dimensionless, Delta k / k] at time t [s]."""
        pass

    def in_dollars(self, t: float, beta: float) -> float:
        """Evaluate reactivity in dollars [$ = rho / beta] at time t."""
        return self(t) / beta


class ConstantReactivity(ReactivityModel):
    """Static reactivity rho(t) = rho_0."""

    def __init__(self, rho_0: float):
        self.rho_0 = float(rho_0)

    def __call__(self, t: float) -> float:
        return self.rho_0


class StepReactivity(ReactivityModel):
    """
    Step reactivity insertion:
        rho(t) = rho_init for t < t_step
        rho(t) = rho_step for t >= t_step
    """

    def __init__(self, rho_step: float, t_step: float = 0.0, rho_init: float = 0.0):
        self.rho_step = float(rho_step)
        self.t_step = float(t_step)
        self.rho_init = float(rho_init)

    def __call__(self, t: float) -> float:
        return self.rho_step if t >= self.t_step else self.rho_init


class RampReactivity(ReactivityModel):
    """
    Linear reactivity ramp:
        rho(t) = rho_init                                    for t < t_start
        rho(t) = rho_init + gamma * (t - t_start)            for t_start <= t < t_end
        rho(t) = rho_init + gamma * (t_end - t_start)        for t >= t_end (if t_end is set)
    """

    def __init__(
        self,
        gamma: float,
        t_start: float = 0.0,
        t_end: Optional[float] = None,
        rho_init: float = 0.0,
    ):
        self.gamma = float(gamma)  # Ramp rate [Delta k / k per s]
        self.t_start = float(t_start)
        self.t_end = float(t_end) if t_end is not None else None
        self.rho_init = float(rho_init)

    def __call__(self, t: float) -> float:
        if t < self.t_start:
            return self.rho_init
        if self.t_end is not None and t >= self.t_end:
            return self.rho_init + self.gamma * (self.t_end - self.t_start)
        return self.rho_init + self.gamma * (t - self.t_start)


class SinusoidalReactivity(ReactivityModel):
    """
    Sinusoidal reactivity perturbation (for frequency-response studies):
        rho(t) = rho_bias + amplitude * sin(2 * pi * frequency * t)
    """

    def __init__(self, amplitude: float, frequency: float, rho_bias: float = 0.0):
        self.amplitude = float(amplitude)
        self.frequency = float(frequency)  # [Hz]
        self.rho_bias = float(rho_bias)

    def __call__(self, t: float) -> float:
        return self.rho_bias + self.amplitude * np.sin(2.0 * np.pi * self.frequency * t)


class CustomReactivity(ReactivityModel):
    """Wraps an arbitrary user-defined callable rho(t)."""

    def __init__(self, fn: Callable[[float], float]):
        self.fn = fn

    def __call__(self, t: float) -> float:
        return float(self.fn(t))


class PRKESystem:
    """
    Encapsulates the 7-ODE Point Reactor Kinetics Equations system.

    State vector:
        y = [n(t), C_1(t), C_2(t), C_3(t), C_4(t), C_5(t), C_6(t)]^T
    """

    def __init__(
        self,
        nuclear_data: NuclearData = U235_THERMAL_KEEPIN,
        reactivity: Optional[ReactivityModel] = None,
        source: Optional[Union[float, Callable[[float], float]]] = None,
    ):
        self.nuclear_data = nuclear_data
        self.reactivity = reactivity if reactivity is not None else ConstantReactivity(0.0)
        if source is None:
            self._source_fn = lambda t: 0.0
        elif callable(source):
            self._source_fn = source
        else:
            s_val = float(source)
            self._source_fn = lambda t: s_val

    def get_source(self, t: float) -> float:
        """Evaluate external source S(t)."""
        return float(self._source_fn(t))

    def jacobian(self, t: float, y: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Compute the exact 7x7 system Jacobian matrix A(t):
            A(t) = [ (rho(t) - beta)/Lambda   lambda_1   lambda_2 ... lambda_6 ]
                   [     beta_1/Lambda       -lambda_1       0    ...     0    ]
                   [     beta_2/Lambda           0       -lambda_2...     0    ]
                   [          ...               ...         ...   ...    ...   ]
                   [     beta_6/Lambda           0           0    ...-lambda_6 ]
        """
        rho = self.reactivity(t)
        beta = self.nuclear_data.beta
        Lambda = self.nuclear_data.Lambda
        beta_i = self.nuclear_data.beta_i
        lambda_i = self.nuclear_data.lambda_i

        A = np.zeros((7, 7), dtype=np.float64)
        # Row 0: neutron population equation
        A[0, 0] = (rho - beta) / Lambda
        A[0, 1:7] = lambda_i

        # Rows 1..6: precursor equations
        A[1:7, 0] = beta_i / Lambda
        for i in range(6):
            A[i + 1, i + 1] = -lambda_i[i]

        return A

    def rhs(self, t: float, y: np.ndarray) -> np.ndarray:
        """
        Evaluate ODE right-hand-side vector:
            f(t, y) = A(t) * y + s(t)
        """
        A = self.jacobian(t, y)
        dydt = A @ y
        dydt[0] += self.get_source(t)
        return dydt

    def equilibrium_precursors(self, n0: float) -> np.ndarray:
        """
        Compute exact steady-state precursor concentrations in secular equilibrium:
            C_{i,0} = (beta_i / (Lambda * lambda_i)) * n0
        """
        Lambda = self.nuclear_data.Lambda
        return (self.nuclear_data.beta_i / (Lambda * self.nuclear_data.lambda_i)) * n0

    def steady_state_source(self, n0: float, rho0: float) -> float:
        """
        Compute external source required for steady-state at reactivity rho0:
            S_0 = -(rho_0 / Lambda) * n_0
        For critical state (rho0 = 0), S_0 = 0.
        """
        return -(rho0 / self.nuclear_data.Lambda) * n0

    def initial_state(
        self,
        n0: float,
        rho0: float = 0.0,
        S0: Optional[float] = None,
    ) -> np.ndarray:
        """
        Generate consistent 7-element equilibrium initial state vector [n0, C1, ..., C6]^T.
        """
        y0 = np.zeros(7, dtype=np.float64)
        y0[0] = n0
        y0[1:7] = self.equilibrium_precursors(n0)
        return y0

    def prompt_jump_asymptotic(self, n0: float, rho_step: float) -> float:
        """
        Evaluate the Prompt Jump Approximation (PJA) asymptotic limit (Lambda -> 0):
            n(0+) = n0 * [ beta / (beta - rho_step) ] = n0 / (1 - $)
        Note: Valid strictly as an asymptotic check for sub-prompt critical steps (rho_step < beta).
        """
        beta = self.nuclear_data.beta
        if rho_step >= beta:
            raise ValueError(
                f"Prompt jump approximation is valid only for sub-prompt-critical steps (rho < beta = {beta}). Got rho = {rho_step}."
            )
        return n0 * (beta / (beta - rho_step))
