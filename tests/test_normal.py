"""Normal lifetime distribution."""
from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from maintkit.distributions import Normal


def test_matches_scipy_norm_on_the_whole_real_line():
    d = Normal()(5.0, 1.5)
    ref = stats.norm(5.0, 1.5)
    x = np.linspace(-2.0, 12.0, 30)
    np.testing.assert_allclose(d.pdf(x), ref.pdf(x), rtol=1e-12)
    np.testing.assert_allclose(d.cdf(x), ref.cdf(x), rtol=1e-12)
    np.testing.assert_allclose(d.reliability(x), ref.sf(x), rtol=1e-12)
    np.testing.assert_allclose(d.ppf([0.01, 0.5, 0.99]), ref.ppf([0.01, 0.5, 0.99]), rtol=1e-12)
    assert d.support() == (-np.inf, np.inf)
    assert d.mean() == pytest.approx(5.0)
    assert d.std() == pytest.approx(1.5)


def test_hazard_is_pdf_over_sf():
    d = Normal()(5.0, 1.0)
    x = np.array([2.0, 5.0, 8.0])
    np.testing.assert_allclose(d.hazard(x), stats.norm.pdf(x, 5, 1) / stats.norm.sf(x, 5, 1), rtol=1e-10)


def test_analytic_score_matches_finite_differences():
    rng = np.random.default_rng(1)
    ti = rng.normal(5.0, 1.0, 40)
    observed = (rng.random(40) > 0.3).astype(int)
    p = np.array([4.8, 1.2])
    g = Normal().nnlf_gradient(p, ti, observed)
    h = 1e-6
    fd = [(Normal().nnlf(p + h * e, ti, observed) - Normal().nnlf(p - h * e, ti, observed)) / (2 * h)
          for e in np.eye(2)]
    np.testing.assert_allclose(g, fd, rtol=1e-5)


def test_complete_data_fit_is_the_sample_mean_and_mle_sd():
    rng = np.random.default_rng(2)
    ti = rng.normal(5.0, 1.0, 200)
    res = Normal().fit(ti, p0=[4.0, 2.0])
    assert res.params[0] == pytest.approx(ti.mean(), rel=1e-5)
    assert res.params[1] == pytest.approx(ti.std(ddof=0), rel=1e-5)


def test_censored_fit_recovers_parameters():
    rng = np.random.default_rng(3)
    t = rng.normal(10.0, 2.0, 2000)
    c = 11.0
    ti = np.minimum(t, c)
    observed = (t <= c).astype(int)
    res = Normal().fit(ti, p0=[9.0, 1.0], observed=observed)
    assert res.params[0] == pytest.approx(10.0, abs=0.15)
    assert res.params[1] == pytest.approx(2.0, abs=0.15)
