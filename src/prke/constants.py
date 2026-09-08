"""
Nuclear engineering delayed neutron constants and validation utilities.

Primary Reference:
    G. R. Keepin, Physics of Nuclear Kinetics, Addison-Wesley, Reading, MA (1965),
    Table 4-1 (Thermal-neutron fission of U-235, 6-group delayed neutron parameters).

Secondary Cross-References:
    - J. J. Duderstadt and L. J. Hamilton, Nuclear Reactor Analysis,
      John Wiley & Sons, New York (1976), Table 2-2.
    - J. R. Lamarsh and A. J. Baratta, Introduction to Nuclear Engineering,
      3rd ed., Prentice Hall, Upper Saddle River, NJ (2001), Table 7.1.
"""

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class NuclearData:
    """
    Immutable container for 6-group delayed-neutron parameters.

    Attributes:
        name: Identification string describing the fission system and source.
        beta_i: 1D numpy array of absolute delayed-neutron fractions [dimensionless].
        lambda_i: 1D numpy array of precursor decay constants [s^-1].
        Lambda: Prompt neutron generation time [s].
    """
    name: str
    beta_i: np.ndarray
    lambda_i: np.ndarray
    Lambda: float

    def __post_init__(self):
        # Convert lists/iterables to read-only float numpy arrays
        beta_arr = np.asarray(self.beta_i, dtype=np.float64)
        lambda_arr = np.asarray(self.lambda_i, dtype=np.float64)
        beta_arr.setflags(write=False)
        lambda_arr.setflags(write=False)
        object.__setattr__(self, "beta_i", beta_arr)
        object.__setattr__(self, "lambda_i", lambda_arr)
        object.__setattr__(self, "Lambda", float(self.Lambda))
        self.validate()

    @property
    def num_groups(self) -> int:
        """Number of delayed precursor groups (6 for baseline)."""
        return len(self.beta_i)

    @property
    def beta(self) -> float:
        """Total effective delayed neutron fraction, beta = sum(beta_i)."""
        return float(np.sum(self.beta_i))

    @property
    def relative_fractions(self) -> np.ndarray:
        """Relative group abundances a_i = beta_i / beta, such that sum(a_i) == 1."""
        return self.beta_i / self.beta

    @property
    def half_lives(self) -> np.ndarray:
        """Group half-lives T_{1/2, i} = ln(2) / lambda_i [s]."""
        return np.log(2.0) / self.lambda_i

    @property
    def mean_lives(self) -> np.ndarray:
        """Group precursor mean lifetimes tau_i = 1 / lambda_i [s]."""
        return 1.0 / self.lambda_i

    @property
    def mean_decay_constant(self) -> float:
        """
        Harmonic average decay constant for 1-group collapsed kinetics:
        lambda_bar = [ 1/beta * sum_i (beta_i / lambda_i) ]^(-1) [s^-1].
        """
        return float(1.0 / (np.sum(self.beta_i / self.lambda_i) / self.beta))

    def validate(self) -> None:
        """
        Execute rigorous mathematical and physical consistency checks.
        Raises ValueError if any consistency condition is violated.
        """
        if self.num_groups != 6:
            raise ValueError(f"Expected 6 delayed neutron groups, got {self.num_groups}.")
        if self.Lambda <= 0.0:
            raise ValueError(f"Prompt generation time Lambda must be strictly positive, got {self.Lambda}.")
        if np.any(self.beta_i <= 0.0):
            raise ValueError(f"All beta_i must be strictly positive: {self.beta_i}")
        if np.any(self.lambda_i <= 0.0):
            raise ValueError(f"All lambda_i must be strictly positive: {self.lambda_i}")
        # Verify strict ordering of decay constants (Group 1 longest lived, Group 6 shortest)
        if not np.all(np.diff(self.lambda_i) > 0.0):
            raise ValueError(
                f"Decay constants lambda_i must be strictly monotonically increasing: {self.lambda_i}"
            )
        # Verify relative yield sum
        rel_sum = np.sum(self.relative_fractions)
        if not np.isclose(rel_sum, 1.0, atol=1e-14):
            raise ValueError(f"Sum of relative fractions must equal 1.0, got {rel_sum}.")


# ==============================================================================
# Canonical Baseline Dataset: U-235 Thermal Fission (Keepin 1965)
# ==============================================================================
# Absolute delayed-neutron fractions beta_i:
# Group 1: 0.000215 (T_1/2 = 55.72 s)
# Group 2: 0.001424 (T_1/2 = 22.72 s)
# Group 3: 0.001274 (T_1/2 = 6.22 s)
# Group 4: 0.002568 (T_1/2 = 2.30 s)
# Group 5: 0.000748 (T_1/2 = 0.61 s)
# Group 6: 0.000273 (T_1/2 = 0.23 s)
# Total beta = 0.006502
# Prompt neutron generation time Lambda = 5.0e-5 s (50 microseconds)
# ==============================================================================

_U235_BETA_I = np.array([
    0.000215,
    0.001424,
    0.001274,
    0.002568,
    0.000748,
    0.000273,
], dtype=np.float64)

_U235_LAMBDA_I = np.array([
    0.0124,
    0.0305,
    0.1110,
    0.3010,
    1.1400,
    3.0100,
], dtype=np.float64)

_U235_LAMBDA_PROMPT = 5.0e-5

U235_THERMAL_KEEPIN = NuclearData(
    name="U-235 Thermal Fission (Keepin 1965 / Duderstadt & Hamilton 1976)",
    beta_i=_U235_BETA_I,
    lambda_i=_U235_LAMBDA_I,
    Lambda=_U235_LAMBDA_PROMPT,
)
