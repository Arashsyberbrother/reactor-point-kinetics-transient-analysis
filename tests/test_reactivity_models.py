"""
Unit tests for reactivity models and dollar conversions.
"""

import pytest
import numpy as np
from prke.constants import U235_THERMAL_KEEPIN
from prke.models import (
    ConstantReactivity,
    StepReactivity,
    RampReactivity,
    SinusoidalReactivity,
    CustomReactivity,
)


class TestReactivityModels:
    """Verifies behavior of time-dependent reactivity models."""

    def test_constant_reactivity(self):
        rho0 = 0.0015
        model = ConstantReactivity(rho0)
        assert model(0.0) == rho0
        assert model(10.0) == rho0
        beta = U235_THERMAL_KEEPIN.beta
        assert np.isclose(model.in_dollars(5.0, beta), rho0 / beta)

    def test_step_reactivity(self):
        rho_step = 0.0020
        t_step = 2.5
        rho_init = -0.0010
        model = StepReactivity(rho_step=rho_step, t_step=t_step, rho_init=rho_init)

        assert model(0.0) == rho_init
        assert model(2.499) == rho_init
        assert model(2.5) == rho_step
        assert model(10.0) == rho_step

    def test_ramp_reactivity_bounded(self):
        gamma = 0.0010  # 100 pcm per second
        t_start = 1.0
        t_end = 5.0
        rho_init = 0.0
        model = RampReactivity(gamma=gamma, t_start=t_start, t_end=t_end, rho_init=rho_init)

        # Before ramp
        assert model(0.5) == 0.0
        # During ramp
        assert np.isclose(model(3.0), gamma * 2.0)
        # At end
        assert np.isclose(model(5.0), gamma * 4.0)
        # After end (flat at final ramp value)
        assert np.isclose(model(10.0), gamma * 4.0)

    def test_sinusoidal_reactivity(self):
        amplitude = 0.0005
        freq = 0.5  # Hz -> period = 2.0 s
        bias = 0.0010
        model = SinusoidalReactivity(amplitude=amplitude, frequency=freq, rho_bias=bias)

        assert np.isclose(model(0.0), bias)
        assert np.isclose(model(0.5), bias + amplitude)   # 1/4 period: sin(pi/2) = 1
        assert np.isclose(model(1.0), bias)               # 1/2 period: sin(pi) = 0
        assert np.isclose(model(1.5), bias - amplitude)   # 3/4 period: sin(3pi/2) = -1

    def test_custom_reactivity(self):
        custom_fn = lambda t: 0.001 * np.exp(-t)
        model = CustomReactivity(custom_fn)
        assert np.isclose(model(0.0), 0.001)
        assert np.isclose(model(1.0), 0.001 * np.exp(-1.0))
