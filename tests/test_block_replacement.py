"""BlockReplacement, and the two failure processes it is meant to take."""
from __future__ import annotations

from math import gamma

import numpy as np
import pytest

from maintkit.distributions import Exponential, Weibull
from maintkit.maintenance_optimization import BlockReplacement
from maintkit.poisson_process import PoissonProcess, PowerLawNHPP
from maintkit.renewal import RenewalProcess


def _weibull(beta=2.5, eta=10.0):
    return Weibull()(beta, scale=eta)


# ------------------------------------------ minimal-repair failure process ----
def test_from_distribution_is_the_matching_power_law():
    """Weibull(beta, eta) under minimal repair is PowerLawNHPP(eta**-beta, beta)."""
    beta, eta = 2.5, 10.0
    a = PoissonProcess.from_distribution(_weibull(beta, eta))
    b = PowerLawNHPP(eta**-beta, beta)
    t = np.linspace(0.1, 30.0, 50)
    np.testing.assert_allclose(a.mean_cumulative_function(t),
                               b.mean_cumulative_function(t), rtol=1e-10)
    np.testing.assert_allclose(a.intensity(t), b.intensity(t), rtol=1e-10)


def test_poisson_mean_cumulative_function_shape():
    proc = PowerLawNHPP(0.01, 2.0)
    assert isinstance(proc.mean_cumulative_function(3.0), float)
    assert proc.mean_cumulative_function(np.ones((2, 3))).shape == (2, 3)


def test_process_from_distribution_cannot_be_fitted():
    with pytest.raises(NotImplementedError):
        PoissonProcess.from_distribution(_weibull()).fit([1.0, 2.0], [0.1, 1.0])


# --------------------------------------------------------------- cost rate ----
def test_cost_rate_is_the_stated_formula():
    proc = RenewalProcess(_weibull(), dt=0.05)
    policy = BlockReplacement(proc, cost_of_failure=5.0, cost_of_pm=1.0)
    T = np.linspace(0.5, 30.0, 40)
    np.testing.assert_allclose(policy.cost_rate(T),
                               (1.0 + 5.0 * proc.mean_cumulative_function(T)) / T)


def test_minimal_repair_optimum_matches_closed_form():
    """C(T) = (cp + cf (T/eta)^beta) / T  =>  T* = eta (cp / (cf (beta-1)))^(1/beta)."""
    beta, eta, cf, cpm = 2.5, 10.0, 5.0, 1.0
    policy = BlockReplacement(PoissonProcess.from_distribution(_weibull(beta, eta)),
                              cost_of_failure=cf, cost_of_pm=cpm)
    T_star, C_star = policy.optimal_timing(T_max=40.0)
    T_exact = eta * (cpm / (cf * (beta - 1))) ** (1 / beta)
    assert T_star == pytest.approx(T_exact, rel=1e-6)
    assert C_star == pytest.approx((cpm + cf * (T_exact / eta) ** beta) / T_exact, rel=1e-10)


def test_renewal_optimum_beats_running_to_failure():
    beta, eta = 2.5, 10.0
    mttf = eta * gamma(1 + 1 / beta)
    policy = BlockReplacement(RenewalProcess(_weibull(beta, eta), dt=0.05),
                              cost_of_failure=5.0, cost_of_pm=1.0)
    T_star, C_star = policy.optimal_timing(T_max=40.0)
    assert 0 < T_star < 40.0
    assert C_star < 5.0 / mttf
    assert C_star == pytest.approx(policy.cost_rate(np.linspace(0.04, 40, 1000)).min(), rel=1e-3)


def test_perfect_repair_costs_less_than_minimal_repair_for_ifr():
    """Same lifetime, same costs: H(T) <= Lambda(T) for an IFR lifetime
    (a renewed unit is younger than a minimally repaired one), so perfect
    repair has the lower cost rate at every T."""
    dist = _weibull()
    T = np.linspace(0.5, 30.0, 60)
    perfect = BlockReplacement(RenewalProcess(dist, dt=0.02), cost_of_failure=5.0, cost_of_pm=1.0)
    minimal = BlockReplacement(PoissonProcess.from_distribution(dist), cost_of_failure=5.0, cost_of_pm=1.0)
    assert np.all(perfect.cost_rate(T) <= minimal.cost_rate(T) + 1e-3)


def test_a_cheaper_failure_pushes_the_optimum_later():
    proc = RenewalProcess(_weibull(), dt=0.05)
    early, _ = BlockReplacement(proc, cost_of_failure=20.0, cost_of_pm=1.0).optimal_timing(40.0)
    late, _ = BlockReplacement(proc, cost_of_failure=3.0, cost_of_pm=1.0).optimal_timing(40.0)
    assert late > early


def test_no_interior_optimum_for_exponential_warns():
    """Constant hazard: C(T) = cp/T + cf/mean decreases, so PM never pays."""
    policy = BlockReplacement(RenewalProcess(Exponential()(scale=5.0), dt=0.05),
                              cost_of_failure=5.0, cost_of_pm=1.0)
    with pytest.warns(RuntimeWarning, match="no interior optimum"):
        T_star, _ = policy.optimal_timing(T_max=20.0)
    assert T_star == 20.0


# -------------------------------------------------------------- validation ----
def test_rejects_a_bare_distribution():
    with pytest.raises(TypeError, match="RenewalProcess"):
        BlockReplacement(_weibull(), cost_of_failure=5.0, cost_of_pm=1.0)


def test_costs_are_keyword_only_and_positive():
    proc = RenewalProcess(_weibull(), dt=0.1)
    with pytest.raises(TypeError):
        BlockReplacement(proc, 5.0, 1.0)
    with pytest.raises(ValueError, match="cost_of_pm"):
        BlockReplacement(proc, cost_of_failure=5.0, cost_of_pm=0.0)


def test_cost_rate_rejects_non_positive_T():
    policy = BlockReplacement(RenewalProcess(_weibull(), dt=0.1), cost_of_failure=5.0, cost_of_pm=1.0)
    with pytest.raises(ValueError):
        policy.cost_rate(0.0)


def test_homogeneous_poisson_process_also_works_with_block_replacement():
    """Constant rate: M(T) = lam*T, so C(T) = cp/T + cf*lam (no interior optimum)."""
    from maintkit.poisson_process import HomogeneousPoissonProcess
    proc = HomogeneousPoissonProcess(0.2)
    assert proc.mean_cumulative_function(10.0) == pytest.approx(2.0)
    policy = BlockReplacement(proc, cost_of_failure=5.0, cost_of_pm=1.0)
    assert policy.cost_rate(4.0) == pytest.approx(1.0 / 4.0 + 5.0 * 0.2)
