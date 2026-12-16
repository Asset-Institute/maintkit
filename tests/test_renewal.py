"""RenewalProcess: the renewal function, moved out of IntervalReplacement."""
from __future__ import annotations

from math import gamma

import numpy as np
import pytest

from maintkit.distributions import Exponential, Weibull
from maintkit.renewal import RenewalProcess


def test_exponential_renewal_function_is_lambda_t():
    """The one case with a closed form: H(t) = t/mean exactly."""
    mean = 5.0
    proc = RenewalProcess(Exponential()(scale=mean), dt=0.02)
    t = np.linspace(0.5, 40.0, 80)
    H = proc.mean_cumulative_function(t)
    assert np.max(np.abs(H - t / mean) / (t / mean)) < 0.005


def test_error_halves_when_dt_halves():
    """First-order accurate in dt."""
    mean = 5.0
    errors = []
    for dt in [0.2, 0.1, 0.05]:
        proc = RenewalProcess(Exponential()(scale=mean), dt=dt)
        errors.append(abs(proc.mean_cumulative_function(15.0) - 15.0 / mean))
    assert errors[0] / errors[1] == pytest.approx(2.0, abs=0.15)
    assert errors[1] / errors[2] == pytest.approx(2.0, abs=0.15)


def test_matches_the_renewal_theorem_asymptote():
    """H(t) -> t/mu + (var - mu^2) / (2 mu^2) for large t."""
    beta, eta = 2.5, 10.0
    mu = eta * gamma(1 + 1 / beta)
    var = eta**2 * (gamma(1 + 2 / beta) - gamma(1 + 1 / beta) ** 2)
    proc = RenewalProcess(Weibull()(beta, scale=eta), dt=0.05)
    expected = 50.0 / mu + (var - mu**2) / (2 * mu**2)
    assert proc.mean_cumulative_function(50.0) == pytest.approx(expected, abs=0.05)


def test_is_non_decreasing_and_starts_at_zero():
    proc = RenewalProcess(Weibull()(2.5, scale=10.0), dt=0.1)
    t, H = proc.renewal_function_on_grid(60.0)
    assert H[0] == 0.0
    assert np.all(np.diff(H) >= -1e-12)


def test_grid_is_extended_on_demand_without_changing_earlier_values():
    proc = RenewalProcess(Weibull()(2.5, scale=10.0), dt=0.1)
    early = proc.mean_cumulative_function(10.0)
    proc.mean_cumulative_function(200.0)  # forces a re-solve on a longer grid
    assert proc.mean_cumulative_function(10.0) == pytest.approx(early, rel=1e-12)


def test_scalar_in_scalar_out_and_shape_kept():
    proc = RenewalProcess(Weibull()(2.5, scale=10.0), dt=0.1)
    assert isinstance(proc.mean_cumulative_function(5.0), float)
    assert proc.mean_cumulative_function(np.ones((2, 3))).shape == (2, 3)


def test_rejects_negative_time_and_bad_step():
    with pytest.raises(ValueError):
        RenewalProcess(Weibull()(2.5, scale=10.0), dt=0.0)
    with pytest.raises(ValueError):
        RenewalProcess(Weibull()(2.5, scale=10.0), dt=0.1).mean_cumulative_function(-1.0)


def _reference_recursion(dist, T, dt):
    """The recursion as it stood in IntervalReplacement before the move,
    copied verbatim so this test does not depend on the deprecated class."""
    time_grid = np.arange(0, T, dt)
    DF = np.diff(dist.cdf(time_grid))
    H = np.zeros(len(time_grid))
    for kk, _ in enumerate(time_grid):
        H[kk] = np.sum((1 + H[0:kk]) * np.flip(DF[0:kk]))
    return time_grid, H


def test_agrees_with_the_original_recursion():
    """Same recursion, same grid: the move must not change the numbers."""
    dist = Weibull()(2.5, scale=10.0)
    t_old, H_old = _reference_recursion(dist, 30.0, 0.1)
    H_new = RenewalProcess(dist, dt=0.1).mean_cumulative_function(t_old)
    np.testing.assert_allclose(H_new, H_old, rtol=1e-10, atol=1e-12)
