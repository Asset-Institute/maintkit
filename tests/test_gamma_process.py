"""Gamma process hierarchy: base, homogeneous, power-law and custom shapes."""
from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from maintkit.gamma_process import (
    CustomGammaProcess,
    GammaProcess,
    HomogeneousGammaProcess,
    PowerLawGammaProcess,
)
from maintkit.inference import FitResult

A, THETA = 0.8, 2.0
PA, PB, PTHETA = 0.5, 1.6, 1.5


def _gamma_paths(shape, times, theta, n, seed):
    """Paths built with plain numpy so the data do not depend on simulate()."""
    rng = np.random.default_rng(seed)
    k = np.diff(shape(np.asarray(times, float)))
    dx = rng.gamma(k, theta, size=(n, k.size))
    x = np.concatenate([np.zeros((n, 1)), np.cumsum(dx, axis=1)], axis=1)
    return [list(times)] * n, [row.tolist() for row in x]


@pytest.fixture(scope="module")
def homogeneous_data():
    return _gamma_paths(lambda t: A * t, np.linspace(0, 50, 51), THETA, 40, seed=11)


@pytest.fixture(scope="module")
def power_data():
    return _gamma_paths(lambda t: PA * t**PB, np.linspace(0, 20, 41), PTHETA, 40, seed=12)


@pytest.fixture(scope="module")
def ragged_data():
    """Runs of different lengths on different inspection grids."""
    rng = np.random.default_rng(13)
    t, x = [], []
    for n in (5, 12, 30, 8):
        times = np.sort(rng.uniform(0, 40, n))
        times[0] = 0.0
        dx = rng.gamma(A * np.diff(times), THETA)
        t.append(times.tolist())
        x.append(np.concatenate([[0.0], np.cumsum(dx)]).tolist())
    return t, x


# ------------------------------------------------------------- parameters --
def test_theta_is_scale_and_beta_is_rate():
    g = HomogeneousGammaProcess(A, THETA)
    assert g.theta == THETA
    assert g.beta == pytest.approx(1 / THETA)
    assert HomogeneousGammaProcess(A, beta=0.25).theta == pytest.approx(4.0)
    g.beta = 0.1
    assert g.theta == pytest.approx(10.0)


def test_theta_and_beta_together_is_an_error():
    with pytest.raises(ValueError, match="not both"):
        HomogeneousGammaProcess(A, theta=1.0, beta=1.0)


def test_wrong_number_of_shape_parameters():
    class TwoParameter(GammaProcess):
        shape_parameter_names = ("a", "b")

    with pytest.raises(ValueError, match="2 shape parameter"):
        TwoParameter(alpha=[1.0], theta=1.0)


def test_parameter_names():
    assert HomogeneousGammaProcess().parameter_names == ("a", "theta")
    assert PowerLawGammaProcess().parameter_names == ("a", "b", "theta")


def test_base_class_needs_a_shape():
    with pytest.raises(NotImplementedError):
        GammaProcess(alpha=[], theta=1.0).shape(1.0)


def test_unset_parameters_raise():
    with pytest.raises(ValueError, match="alpha is not set"):
        HomogeneousGammaProcess().transition_distribution(1.0, 1.0)
    with pytest.raises(ValueError, match="theta is not set"):
        HomogeneousGammaProcess(a=1.0).transition_distribution(1.0, 1.0)


# ---------------------------------------------------------- distributions --
@pytest.mark.parametrize("kind", ["pdf", "logpdf", "cdf", "sf"])
def test_homogeneous_transition_is_scipy_gamma(kind):
    g = HomogeneousGammaProcess(A, THETA)
    x = np.linspace(1.0, 60.0, 9)
    expected = getattr(stats.gamma, kind)(x - 3.0, A * 25.0, scale=THETA)
    np.testing.assert_allclose(g.transition_distribution(x, 25.0, 3.0, type=kind), expected)


def test_homogeneous_transition_does_not_depend_on_age():
    g = HomogeneousGammaProcess(A, THETA)
    x = np.linspace(1.0, 60.0, 9)
    for t0 in (0.0, 7.5, 100.0):
        np.testing.assert_allclose(
            g.transition_distribution(x, 25.0, 0.0, t0=t0),
            g.transition_distribution(x, 25.0, 0.0),
        )


def test_power_law_transition_depends_on_age():
    g = PowerLawGammaProcess(PA, PB, PTHETA)
    t0, w = 10.0, 2.0
    k = PA * ((t0 + w) ** PB - t0**PB)
    assert g.transition_distribution(5.0, w, 1.0, t0=t0) == pytest.approx(
        stats.gamma.cdf(4.0, k, scale=PTHETA)
    )
    assert g.transition_distribution(5.0, w, 1.0, t0=t0) != pytest.approx(
        g.transition_distribution(5.0, w, 1.0, t0=0.0)
    )


def test_power_law_with_b_one_is_homogeneous():
    p = PowerLawGammaProcess(A, 1.0, THETA)
    h = HomogeneousGammaProcess(A, THETA)
    x = np.linspace(1.0, 60.0, 9)
    np.testing.assert_allclose(
        p.transition_distribution(x, 25.0, 0.0, t0=13.0),
        h.transition_distribution(x, 25.0, 0.0),
    )


def test_mean_variance_and_rates():
    g = HomogeneousGammaProcess(A, THETA)
    assert g.mean(10.0, x0=1.0) == pytest.approx(1.0 + A * THETA * 10)
    assert g.variance(10.0) == pytest.approx(A * THETA**2 * 10)
    assert g.mean_rate == pytest.approx(A * THETA)
    assert g.variance_rate == pytest.approx(A * THETA**2)


def test_first_passage_is_upper_incomplete_gamma():
    from scipy.special import gammaincc

    g = PowerLawGammaProcess(PA, PB, PTHETA)
    L, w, x0, t0 = 30.0, 6.0, 4.0, 5.0
    k = PA * ((t0 + w) ** PB - t0**PB)
    assert g.first_passage_cdf(L, w, x0, t0) == pytest.approx(gammaincc(k, (L - x0) / PTHETA))
    assert g.first_passage_cdf(L, w, x0=L + 1) == 1.0
    w_grid = np.linspace(0.5, 40, 30)
    assert np.all(np.diff(g.first_passage_cdf(L, w_grid)) >= 0)


# --------------------------------------------------------------- simulate --
def test_simulate_shape_start_and_monotone():
    g = PowerLawGammaProcess(PA, PB, PTHETA)
    times = np.linspace(2.0, 20.0, 19)
    X = g.simulate(times, initial=5.0, num_samples=7, random_state=0)
    assert X.shape == (7, 19)
    np.testing.assert_allclose(X[:, 0], 5.0)
    assert np.all(np.diff(X, axis=1) >= 0)


def test_simulate_is_reproducible():
    g = HomogeneousGammaProcess(A, THETA)
    times = np.linspace(0, 10, 11)
    np.testing.assert_array_equal(
        g.simulate(times, num_samples=3, random_state=4), g.simulate(times, num_samples=3, random_state=4)
    )


def test_simulate_moments_from_age():
    g = PowerLawGammaProcess(PA, PB, PTHETA)
    X = g.simulate([10.0, 15.0], num_samples=40000, random_state=5)[:, -1]
    assert X.mean() == pytest.approx(g.mean(5.0, t0=10.0), rel=0.02)
    assert X.var() == pytest.approx(g.variance(5.0, t0=10.0), rel=0.05)


# ------------------------------------------------------------- likelihood --
def test_nnlf_handles_ragged_runs(ragged_data):
    t, x = ragged_data
    g = HomogeneousGammaProcess()
    expected = 0.0
    for run_t, run_x in zip(t, x):
        dx = np.maximum(np.diff(run_x), g.increment_floor)
        expected -= np.sum(stats.gamma.logpdf(dx, A * np.diff(run_t), scale=THETA))
    assert g.nnlf([A, THETA], t, x) == pytest.approx(expected)


def test_nnlf_invalid_parameters_are_inf(homogeneous_data):
    t, x = homogeneous_data
    g = HomogeneousGammaProcess()
    assert g.nnlf([A, -1.0], t, x) == np.inf
    assert g.nnlf([-A, THETA], t, x) == np.inf


@pytest.mark.parametrize(
    "model,p",
    [(HomogeneousGammaProcess(), [A, THETA]), (PowerLawGammaProcess(), [PA, PB, PTHETA])],
)
def test_analytic_gradient_matches_finite_differences(model, p, power_data):
    t, x = power_data
    p = np.asarray(p, float)
    g = model.nnlf_gradient(p, t, x)
    h = 1e-6
    fd = np.array([
        (model.nnlf(p + h * e, t, x) - model.nnlf(p - h * e, t, x)) / (2 * h)
        for e in np.eye(p.size)
    ])
    np.testing.assert_allclose(g, fd, rtol=1e-5)


def test_gradient_needs_a_jacobian(homogeneous_data):
    t, x = homogeneous_data
    c = CustomGammaProcess(lambda t, a: a * t)
    with pytest.raises(NotImplementedError):
        c.nnlf_gradient([A, THETA], t, x)


def test_decreasing_run_is_rejected():
    with pytest.raises(ValueError, match="non-decreasing"):
        HomogeneousGammaProcess().nnlf([A, THETA], [0, 1, 2], [0.0, 1.0, 0.5])


def test_non_increasing_times_are_rejected():
    with pytest.raises(ValueError, match="strictly increasing"):
        HomogeneousGammaProcess().nnlf([A, THETA], [0, 1, 1], [0.0, 1.0, 2.0])


# -------------------------------------------------------------------- fit --
def test_moment_estimates_are_close(homogeneous_data):
    t, x = homogeneous_data
    g = HomogeneousGammaProcess()
    a, theta = g._starting_values(*g._increments(t, x))
    assert a == pytest.approx(A, rel=0.15)
    assert theta == pytest.approx(THETA, rel=0.15)


def test_homogeneous_fit_returns_fitresult(homogeneous_data):
    r = HomogeneousGammaProcess().fit(*homogeneous_data)
    assert isinstance(r, FitResult)
    assert r.names == ("a", "theta")
    assert r.ci.shape == (2, 2)
    assert r.params[0] == pytest.approx(A, rel=0.1)
    assert r.params[1] == pytest.approx(THETA, rel=0.1)


def test_profile_and_numerical_fits_agree(homogeneous_data):
    g = HomogeneousGammaProcess()
    profile = g.fit(*homogeneous_data)
    numerical = g.fit(*homogeneous_data, method="numerical")
    np.testing.assert_allclose(profile.params, numerical.params, rtol=1e-5)
    assert profile.nnlf <= numerical.nnlf + 1e-8


def test_profile_mle_zeroes_the_score(ragged_data):
    t, x = ragged_data
    g = HomogeneousGammaProcess()
    p = g.fit(t, x).params
    np.testing.assert_allclose(g.nnlf_gradient(p, t, x), 0.0, atol=1e-6)


def test_profile_fit_matches_custom_linear_shape(ragged_data):
    """The generic optimiser on f(t)=a*t reaches the same point."""
    t, x = ragged_data
    profile = HomogeneousGammaProcess().fit(t, x)
    generic = CustomGammaProcess(lambda t, a: a * t).fit(t, x)
    np.testing.assert_allclose(profile.params, generic.params, rtol=1e-4)


def test_deterministic_data_has_no_profile_maximum():
    t = [0.0, 1.0, 2.0, 3.0]
    x = [0.0, 2.0, 4.0, 6.0]
    with pytest.raises(ValueError, match="deterministic"):
        HomogeneousGammaProcess().fit(t, x)


def test_fit_inplace(homogeneous_data):
    g = HomogeneousGammaProcess()
    r = g.fit(*homogeneous_data, inplace=True)
    assert g.a == pytest.approx(r.params[0])
    assert g.theta == pytest.approx(r.params[1])
    assert g.parameter_source == "estimated"
    assert g.parameter_covariance.shape == (2, 2)


def test_power_law_fit_recovers_truth(power_data):
    r = PowerLawGammaProcess().fit(*power_data)
    assert r.names == ("a", "b", "theta")
    np.testing.assert_allclose(r.params, [PA, PB, PTHETA], rtol=0.1)
    assert np.all(r.ci[:, 0] < r.params) and np.all(r.params < r.ci[:, 1])


def test_power_law_beats_homogeneous_on_accelerating_data(power_data):
    lr = 2 * (HomogeneousGammaProcess().fit(*power_data).nnlf - PowerLawGammaProcess().fit(*power_data).nnlf)
    assert lr > 3.84


# ----------------------------------------------------------------- custom --
def test_custom_names_from_signature():
    c = CustomGammaProcess(lambda t, a, b: a * t**b)
    assert c.parameter_names == ("a", "b", "theta")


def test_custom_star_args_need_names():
    with pytest.raises(ValueError, match="names"):
        CustomGammaProcess(lambda t, *p: p[0] * t)
    c = CustomGammaProcess(lambda t, *p: p[0] * t, names=("rate",))
    assert c.parameter_names == ("rate", "theta")


def test_custom_jacobian_enables_gradient(power_data):
    t, x = power_data
    c = CustomGammaProcess(
        lambda t, a, b: a * t**b,
        jacobian=lambda t, a, b: np.stack([t**b, a * t**b * np.log(np.where(t > 0, t, 1.0))], axis=-1),
    )
    p = [PA, PB, PTHETA]
    np.testing.assert_allclose(c.nnlf_gradient(p, t, x), PowerLawGammaProcess().nnlf_gradient(p, t, x))


@pytest.mark.parametrize(
    "f,match",
    [
        (lambda t, a: a * t + 1.0, "f\\(0\\)=0"),
        (lambda t, a: -a * t, "strictly increasing"),
        (lambda t, a: a, "vectorised"),
        (lambda t, a: a * np.log(t), "f\\(0\\)=0|finite"),
    ],
)
def test_custom_validation(f, match):
    with np.errstate(divide="ignore"):
        with pytest.raises(ValueError, match=match):
            CustomGammaProcess(f)


def test_custom_rejects_non_callable():
    with pytest.raises(TypeError):
        CustomGammaProcess(3.0)
