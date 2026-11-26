"""HomogeneousPoissonProcess: closed forms, base-class consistency, fitting."""
from __future__ import annotations

import numpy as np
import pytest
from scipy import stats
from scipy.integrate import quad

from maintkit.inference import FitResult
from maintkit.poisson_process import (
    HomogeneousPoissonProcess,
    PoissonProcess,
    PowerLawNHPP,
)

RATE = 0.05
HORIZON = 200.0


class ConstPP(PoissonProcess):
    """Constant intensity through the base-class quadrature path only."""
    def intensity(self, t):
        return self.parameters[0]


@pytest.fixture(scope="module")
def events():
    """Arrivals built with plain numpy (exponential gaps), not the simulator."""
    rng = np.random.default_rng(21)
    out = []
    for _ in range(30):
        t, times = 0.0, []
        while True:
            t += rng.exponential(1 / RATE)
            if t > HORIZON:
                break
            times.append(float(t))
        out.append(times)
    return out, [HORIZON] * 30


# ---------------------------------------------------------------- basics --
def test_rate_property_and_parameters():
    h = HomogeneousPoissonProcess(RATE)
    assert h.rate == RATE and h.parameters == [RATE]
    h.rate = 0.2
    assert h.parameters == [0.2]
    assert HomogeneousPoissonProcess().rate is None
    assert HomogeneousPoissonProcess.parameter_names == ("rate",)


def test_intensity_is_constant_and_vectorised():
    h = HomogeneousPoissonProcess(RATE)
    np.testing.assert_allclose(h.intensity([0.0, 1.0, 50.0]), RATE)
    np.testing.assert_allclose(h.log_intensity([1.0, 50.0]), np.log(RATE))


def test_cumulative_intensity_matches_quadrature():
    h = HomogeneousPoissonProcess(RATE)
    t1 = np.array([3.0, 10.0, 40.0])
    t0 = np.array([1.0, 0.0, 25.0])
    expected = ConstPP([RATE]).cumulative_intensity(t1, t0=t0)
    np.testing.assert_allclose(h.cumulative_intensity(t1, t0=t0), expected)


def test_reliability_is_exponential_and_memoryless():
    h = HomogeneousPoissonProcess(RATE)
    w = np.array([0.0, 5.0, 20.0])
    np.testing.assert_allclose(h.reliability(w), np.exp(-RATE * w))
    for t0 in (0.0, 13.0, 150.0):
        np.testing.assert_allclose(h.reliability(w, t0=t0), h.reliability(w))


def test_pdf_of_next_event_is_exponential():
    h = HomogeneousPoissonProcess(RATE)
    t = np.array([12.0, 30.0])
    np.testing.assert_allclose(h.pdf(t, t_previous=10.0), stats.expon.pdf(t - 10.0, scale=1 / RATE))
    assert quad(lambda s: h.pdf(s, 10.0), 10.0, np.inf)[0] == pytest.approx(1.0)


def test_equivalent_to_power_law_with_b_one(events):
    t, tau = events
    h = HomogeneousPoissonProcess(RATE)
    p = PowerLawNHPP(RATE, 1.0)
    assert h.nnlf([RATE], t, tau) == pytest.approx(p.nnlf([RATE, 1.0], t, tau))
    np.testing.assert_allclose(h.reliability(7.0, t0=30.0), p.reliability(7.0, t0=30.0))


# ------------------------------------------------------------- simulation --
def test_random_arrival_times_shape_and_window():
    h = HomogeneousPoissonProcess(RATE)
    t = h.random_arrival_times([100.0, 50.0, 80.0], t0=10.0, size=3, random_state=0)
    assert len(t) == 3
    for times, T in zip(t, [100.0, 50.0, 80.0]):
        assert all(10.0 <= x <= T for x in times)
        assert times == sorted(times)


def test_random_arrival_times_are_reproducible():
    h = HomogeneousPoissonProcess(RATE)
    assert h.random_arrival_times(100.0, size=4, random_state=3) == h.random_arrival_times(100.0, size=4, random_state=3)


def test_random_arrival_times_count_and_gaps():
    h = HomogeneousPoissonProcess(0.5)
    t = h.random_arrival_times(100.0, size=400, random_state=1)
    counts = np.array([len(x) for x in t])
    assert counts.mean() == pytest.approx(50.0, rel=0.02)
    assert counts.var() == pytest.approx(50.0, rel=0.15)
    gaps = np.concatenate([np.diff([0.0] + x) for x in t if x])
    # the first gap is exponential; later gaps too -- check the mean
    assert gaps.mean() == pytest.approx(2.0, rel=0.05)


def test_random_arrival_times_validates_T():
    h = HomogeneousPoissonProcess(RATE)
    with pytest.raises(ValueError, match="suspension times"):
        h.random_arrival_times([100.0], size=2)
    with pytest.raises(TypeError):
        h.random_arrival_times("100", size=2)


# -------------------------------------------------------------- likelihood --
def test_gradient_matches_finite_differences(events):
    t, tau = events
    h = HomogeneousPoissonProcess()
    p = np.array([0.04])
    eps = 1e-7
    fd = (h.nnlf(p + eps, t, tau) - h.nnlf(p - eps, t, tau)) / (2 * eps)
    assert h.nnlf_gradient(p, t, tau)[0] == pytest.approx(fd, rel=1e-6)


def test_gradient_skips_assets_without_truncation(events):
    t, _ = events
    h = HomogeneousPoissonProcess()
    tau = [None] * 15 + [HORIZON] * 15
    p = np.array([0.04])
    eps = 1e-7
    fd = (h.nnlf(p + eps, t, tau) - h.nnlf(p - eps, t, tau)) / (2 * eps)
    assert h.nnlf_gradient(p, t, tau)[0] == pytest.approx(fd, rel=1e-6)


# --------------------------------------------------------------------- fit --
def test_fit_is_events_over_exposure(events):
    t, tau = events
    r = HomogeneousPoissonProcess().fit(t, tau)
    n = sum(len(x) for x in t)
    assert isinstance(r, FitResult)
    assert r.names == ("rate",)
    assert r.params[0] == pytest.approx(n / (30 * HORIZON))
    assert r.se[0] == pytest.approx(r.params[0] / np.sqrt(n), rel=1e-4)
    assert r.ci[0, 0] < RATE < r.ci[0, 1]


def test_fit_agrees_with_generic_optimiser(events):
    t, tau = events
    closed = HomogeneousPoissonProcess().fit(t, tau)
    generic = PoissonProcess.fit(HomogeneousPoissonProcess(), t, [0.03], tau)
    np.testing.assert_allclose(closed.params, generic.params, rtol=1e-5)


def test_fit_defaults_truncation_to_last_event(events):
    t, _ = events
    r = HomogeneousPoissonProcess().fit(t)
    n = sum(len(x) for x in t)
    assert r.params[0] == pytest.approx(n / sum(max(x) for x in t))


def test_fit_with_no_events_raises():
    with pytest.raises(ValueError, match="no events"):
        HomogeneousPoissonProcess().fit([[], []], [10.0, 10.0])


def test_fit_rejects_truncation_before_last_event():
    with pytest.raises(ValueError, match="Invalid truncation"):
        HomogeneousPoissonProcess().fit([[1.0, 5.0]], [4.0])


# ---------------------------------------------------------- interval data --
@pytest.fixture(scope="module")
def interval_counts():
    rng = np.random.default_rng(22)
    ins = [[0.0, 10.0, 25.0, 40.0], [5.0, 20.0, 60.0], [0.0, 30.0]]
    ni = [rng.poisson(RATE * np.diff(x)).tolist() for x in ins]
    return ni, ins


def test_fit_interval_is_events_over_inspected_time(interval_counts):
    ni, ins = interval_counts
    r = HomogeneousPoissonProcess().fit_interval(ni, ins)
    total = sum(sum(x) for x in ni)
    exposure = sum(x[-1] - x[0] for x in ins)
    assert r.params[0] == pytest.approx(total / exposure)


def test_fit_interval_cumulative_counts(interval_counts):
    ni, ins = interval_counts
    cumulative = [np.concatenate([[0], np.cumsum(x)]).tolist() for x in ni]
    a = HomogeneousPoissonProcess().fit_interval(ni, ins)
    b = HomogeneousPoissonProcess().fit_interval(cumulative, ins, cumulative=True)
    np.testing.assert_allclose(a.params, b.params)


def test_fit_interval_agrees_with_generic_optimiser(interval_counts):
    ni, ins = interval_counts
    closed = HomogeneousPoissonProcess().fit_interval(ni, ins)
    generic = PoissonProcess.fit_interval(HomogeneousPoissonProcess(), ni, ins, [0.03])
    np.testing.assert_allclose(closed.params, generic.params, rtol=1e-5)


# ---------------------------------------------------------------- MCF band --
def test_mcf_confidence_interval(events):
    t, tau = events
    h = HomogeneousPoissonProcess()
    r = h.fit(t, tau)
    h.rate = r.params[0]
    grid = np.array([0.0, 50.0, 200.0])
    lo, hi = h.mcf_confidence_interval(grid, r.cov)
    M = h.cumulative_intensity(grid)
    assert np.all(lo <= M) and np.all(M <= hi)
    # constant relative width, matching the rate's own log-scale interval
    np.testing.assert_allclose(hi[1:] / M[1:], r.ci[0, 1] / r.params[0], rtol=1e-6)
    np.testing.assert_allclose(lo[1:] / M[1:], r.ci[0, 0] / r.params[0], rtol=1e-6)
