"""AgeReplacement: cost rate, its two equivalent forms, and the optimum."""
from __future__ import annotations

from math import gamma

import numpy as np
import pytest
from scipy.integrate import quad

from maintkit.distributions import Exponential, Normal, Weibull
from maintkit.maintenance_optimization import AgeReplacement, BlockReplacement
from maintkit.renewal import RenewalProcess

LECTURE = dict(beta=4.0, eta=130.0, cf=2700.0, cpm=700.0)


def _lecture_policy():
    d = Weibull()(LECTURE["beta"], scale=LECTURE["eta"])
    return d, AgeReplacement(d, cost_of_failure=LECTURE["cf"], cost_of_pm=LECTURE["cpm"])


@pytest.mark.parametrize("dist", [Weibull()(4.0, scale=130.0), Weibull()(0.8, scale=10.0),
                                  Normal()(5.0, 1.0)])
def test_cycle_length_matches_quad(dist):
    policy = AgeReplacement(dist, cost_of_failure=5.0, cost_of_pm=1.0)
    scale = float(dist.mean())
    T = np.array([0.1, 0.5, 1.0, 2.0, 3.0]) * scale
    expected = [quad(dist.sf, 0, t, limit=200)[0] for t in T]
    np.testing.assert_allclose(policy.expected_cycle_length(T), expected, rtol=1e-9)
    # order of the requested times must not matter
    np.testing.assert_allclose(policy.expected_cycle_length(T[::-1]), expected[::-1], rtol=1e-9)


def test_cost_rate_equals_the_lecture_formula_with_the_truncated_mean():
    d, policy = _lecture_policy()
    T = np.arange(10.0, 251.0, 1.0)
    R, F = d.reliability(T), d.cdf(T)
    lecture = (LECTURE["cpm"] * R + LECTURE["cf"] * F) / (T * R + d.truncated_mean(T) * F)
    np.testing.assert_allclose(policy.cost_rate(T), lecture, rtol=1e-9)


def test_optimum_satisfies_the_first_order_condition():
    r"""dC/dT = 0  <=>  h(T) \int_0^T R - F(T) = c_p / (c_f - c_p)."""
    d, policy = _lecture_policy()
    T_star, C_star = policy.optimal_timing(T_max=250.0)
    lhs = d.hazard(T_star) * policy.expected_cycle_length(T_star) - d.cdf(T_star)
    assert lhs == pytest.approx(LECTURE["cpm"] / (LECTURE["cf"] - LECTURE["cpm"]), rel=1e-6)
    assert C_star == pytest.approx(policy.cost_rate(T_star))


def test_tends_to_run_to_failure_cost():
    d, policy = _lecture_policy()
    beta, eta = LECTURE["beta"], LECTURE["eta"]
    mttf = eta * gamma(1 + 1 / beta)
    assert policy.cost_rate(10 * eta) == pytest.approx(LECTURE["cf"] / mttf, rel=1e-9)


def test_age_beats_block_with_perfect_repair():
    """Barlow-Proschan: the optimal age policy is never worse than the optimal
    block policy with perfect repair."""
    d, age = _lecture_policy()
    block = BlockReplacement(RenewalProcess(d, dt=0.05), cost_of_failure=LECTURE["cf"],
                             cost_of_pm=LECTURE["cpm"])
    _, C_age = age.optimal_timing(250.0)
    _, C_block = block.optimal_timing(250.0)
    assert C_age <= C_block + 1e-9


def test_exponential_has_no_interior_optimum():
    policy = AgeReplacement(Exponential()(scale=5.0), cost_of_failure=5.0, cost_of_pm=1.0)
    with pytest.warns(RuntimeWarning, match="no interior optimum"):
        T_star, _ = policy.optimal_timing(T_max=50.0)
    assert T_star == 50.0


def test_validation():
    d = Weibull()(4.0, scale=130.0)
    with pytest.raises(TypeError):
        AgeReplacement(d, 2700.0, 700.0)
    with pytest.raises(TypeError, match="cdf"):
        AgeReplacement(object(), cost_of_failure=1.0, cost_of_pm=1.0)
    with pytest.raises(ValueError, match="cost_of_failure"):
        AgeReplacement(d, cost_of_failure=-1.0, cost_of_pm=1.0)
    with pytest.raises(ValueError):
        AgeReplacement(d, cost_of_failure=1.0, cost_of_pm=1.0).cost_rate([10.0, 0.0])


def test_scalar_in_scalar_out():
    _, policy = _lecture_policy()
    assert isinstance(policy.cost_rate(100.0), float)
    assert isinstance(policy.expected_cycle_length(100.0), float)
