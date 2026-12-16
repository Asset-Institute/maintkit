"""E[X | X <= T]: the closed form for Weibull against numerical integration
(the Python version of the lecture's verification plot)."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import quad

from maintkit.distributions import (
    Exponential, Normal, ReliabilityDistribution, Weibull,
)


@pytest.mark.parametrize("beta,eta", [(4.0, 130.0), (0.7, 10.0), (2.5, 1.0)])
def test_weibull_closed_form_matches_numerical_integration(beta, eta):
    T = np.linspace(0.05 * eta, 2.5 * eta, 25)
    closed = Weibull()(beta, scale=eta).truncated_mean(T)
    numerical = ReliabilityDistribution.truncated_mean(Weibull(), T, beta, scale=eta)
    np.testing.assert_allclose(closed, numerical, rtol=1e-8)


def test_weibull_tends_to_the_mean_for_large_T():
    d = Weibull()(4.0, scale=130.0)
    assert d.truncated_mean(5000.0) == pytest.approx(d.mean(), rel=1e-10)


def test_exponential_closed_form():
    """E[X | X<=T] = theta - T e^{-T/theta} / (1 - e^{-T/theta})."""
    theta, T = 5.0, np.array([1.0, 5.0, 20.0])
    expected = theta - T * np.exp(-T / theta) / (1 - np.exp(-T / theta))
    np.testing.assert_allclose(Exponential()(scale=theta).truncated_mean(T), expected, rtol=1e-8)


def test_normal_at_the_mean():
    """E[X | X<=mu] = mu - sigma sqrt(2/pi)."""
    assert Normal()(5.0, 1.0).truncated_mean(5.0) == pytest.approx(5.0 - np.sqrt(2 / np.pi), rel=1e-8)


def test_cycle_length_identity():
    """T R(T) + Mbar(T) F(T) = int_0^T R(t) dt for a non-negative lifetime:
    the two ways of writing the age-replacement denominator agree."""
    d = Weibull()(4.0, scale=130.0)
    for T in [40.0, 100.0, 200.0]:
        lhs = T * d.reliability(T) + d.truncated_mean(T) * d.cdf(T)
        rhs = quad(d.reliability, 0, T)[0]
        assert lhs == pytest.approx(rhs, rel=1e-8)


def test_shape_and_nan_where_no_mass():
    d = Weibull()(2.0, scale=1.0)
    assert isinstance(d.truncated_mean(0.5), float)
    assert d.truncated_mean(np.ones((2, 3))).shape == (2, 3)
    assert np.isnan(d.truncated_mean(0.0))
