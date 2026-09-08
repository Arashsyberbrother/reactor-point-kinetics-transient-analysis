"""
Unit tests for nuclear delayed-neutron constants and consistency validation.
"""

import pytest
import numpy as np
from prke.constants import NuclearData, U235_THERMAL_KEEPIN


class TestConstantsConsistency:
    """Rigorous consistency checks on Keepin U-235 thermal baseline data."""

    def test_six_groups_present(self):
        """Must contain exactly 6 delayed neutron groups."""
        assert U235_THERMAL_KEEPIN.num_groups == 6
        assert len(U235_THERMAL_KEEPIN.beta_i) == 6
        assert len(U235_THERMAL_KEEPIN.lambda_i) == 6

    def test_positivity_of_parameters(self):
        """All nuclear parameters must be strictly positive."""
        assert U235_THERMAL_KEEPIN.Lambda > 0.0
        assert np.all(U235_THERMAL_KEEPIN.beta_i > 0.0)
        assert np.all(U235_THERMAL_KEEPIN.lambda_i > 0.0)

    def test_total_beta_is_exact_sum(self):
        """Total beta must equal the exact sum of group fractions beta_i."""
        calculated_sum = float(np.sum(U235_THERMAL_KEEPIN.beta_i))
        assert U235_THERMAL_KEEPIN.beta == calculated_sum
        assert np.isclose(U235_THERMAL_KEEPIN.beta, 0.006502, atol=1e-12)

    def test_relative_fractions_sum_to_unity(self):
        """Relative abundances a_i = beta_i / beta must sum to 1.0 within machine precision."""
        rel_fracs = U235_THERMAL_KEEPIN.relative_fractions
        assert np.isclose(np.sum(rel_fracs), 1.0, atol=1e-14)

    def test_strict_ordering_of_decay_constants(self):
        """Decay constants must be strictly monotonically increasing: lambda_1 < ... < lambda_6."""
        lambdas = U235_THERMAL_KEEPIN.lambda_i
        for i in range(len(lambdas) - 1):
            assert lambdas[i] < lambdas[i + 1]

    def test_half_lives_and_mean_lives_consistency(self):
        """T_1/2 = ln(2) / lambda and tau = 1 / lambda."""
        lambdas = U235_THERMAL_KEEPIN.lambda_i
        t_half = U235_THERMAL_KEEPIN.half_lives
        tau = U235_THERMAL_KEEPIN.mean_lives

        assert np.allclose(t_half * lambdas, np.log(2.0), atol=1e-14)
        assert np.allclose(tau * lambdas, 1.0, atol=1e-14)

    def test_dataclass_immutability(self):
        """NuclearData instances must be frozen/immutable to prevent accidental mutation."""
        with pytest.raises(Exception):
            U235_THERMAL_KEEPIN.Lambda = 1.0e-4

    def test_validation_rejects_invalid_data(self):
        """Validation must catch non-positive parameters or ordering violations."""
        with pytest.raises(ValueError):
            NuclearData(
                name="Invalid Lambda",
                beta_i=U235_THERMAL_KEEPIN.beta_i,
                lambda_i=U235_THERMAL_KEEPIN.lambda_i,
                Lambda=-1.0e-5,
            )

        with pytest.raises(ValueError):
            # Unordered decay constants
            bad_lambdas = np.array([0.1, 0.01, 0.2, 0.3, 1.0, 3.0])
            NuclearData(
                name="Unordered Lambdas",
                beta_i=U235_THERMAL_KEEPIN.beta_i,
                lambda_i=bad_lambdas,
                Lambda=5.0e-5,
            )
