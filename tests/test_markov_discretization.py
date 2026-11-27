"""Tests for maintkit.markov_discretization."""
import numpy as np
import pytest
import scipy.stats as sps

from maintkit.gamma_process import HomogeneousGammaProcess
from maintkit.markov_discretization import cell_probabilities, transition_matrix

GRID = np.arange(0.0, 1.0 + 1e-12, 0.1)
EDGES = (GRID[:-1] + GRID[1:]) / 2


def test_cells_are_bounded_by_midpoints():
    p = cell_probabilities(sps.uniform(0.0, 3.0).cdf, [0.0, 1.0, 3.0])
    np.testing.assert_allclose(p, [0.5 / 3, 1.5 / 3, 1.0 / 3])


def test_cell_probabilities_match_cdf_differences():
    dist = sps.norm(0.42, 0.2)
    p = cell_probabilities(dist.cdf, GRID)
    expected = np.diff(np.concatenate([[0.0], dist.cdf(EDGES), [1.0]]))
    np.testing.assert_allclose(p, expected)
    assert p.sum() == pytest.approx(1.0, abs=1e-15)
    assert p[0] == pytest.approx(dist.cdf(0.05))          # lower tail lumped into state 0
    assert p[-1] == pytest.approx(dist.sf(0.95))          # upper tail lumped into the last state


def test_increment_kernel():
    D = sps.gamma(2.0, scale=0.07)
    P = transition_matrix(lambda x, s: D.cdf(x - s), GRID)
    assert P.shape == (GRID.size, GRID.size)
    np.testing.assert_allclose(P.sum(axis=1), 1.0, atol=1e-14)
    for i, s in enumerate(GRID):
        np.testing.assert_allclose(P[i], cell_probabilities(lambda x: D.cdf(x - s), GRID))
    # a non-negative increment never moves down a cell, and the top state is absorbing
    assert np.all(np.tril(P, -1) == 0)
    assert P[-1, -1] == 1.0


def test_reset_kernel_has_identical_rows():
    L = sps.weibull_min(0.8, scale=0.2)
    R = transition_matrix(lambda x, s: L.cdf(x), GRID)      # independent of s
    np.testing.assert_array_equal(R, np.tile(cell_probabilities(L.cdf, GRID), (GRID.size, 1)))


def test_state_dependent_kernel():
    rho, sigma = 0.6, 0.15
    P = transition_matrix(lambda x, s: sps.norm.cdf(x, rho * s, sigma), GRID)
    for i, s in enumerate(GRID):
        np.testing.assert_allclose(P[i], cell_probabilities(sps.norm(rho * s, sigma).cdf, GRID))


def test_gamma_process_kernel_matches_monte_carlo():
    wear = HomogeneousGammaProcess(a=4.0, theta=0.02)
    P = transition_matrix(lambda x, s: wear.transition_distribution(x, 1.0, s), GRID)
    rng = np.random.default_rng(1)
    start = 3
    x = GRID[start] + rng.gamma(4.0, 0.02, size=200_000)
    idx = np.clip(np.searchsorted(EDGES, x, side="left"), 0, GRID.size - 1)
    freq = np.bincount(idx, minlength=GRID.size) / x.size
    np.testing.assert_allclose(freq, P[start], atol=4e-3)


def test_single_point_grid():
    np.testing.assert_array_equal(transition_matrix(lambda x, s: sps.norm.cdf(x - s), [0.0]), [[1.0]])
    np.testing.assert_array_equal(cell_probabilities(sps.norm.cdf, [0.0]), [1.0])


@pytest.mark.parametrize("grid", [[], [0.0, 0.0], [1.0, 0.5], [[0.0, 1.0]], [0.0, np.inf]])
def test_bad_grids(grid):
    with pytest.raises(ValueError, match="grid"):
        cell_probabilities(sps.norm.cdf, grid)
    with pytest.raises(ValueError, match="grid"):
        transition_matrix(lambda x, s: sps.norm.cdf(x - s), grid)


def test_bad_cdfs():
    with pytest.raises(ValueError, match="vectorised"):
        cell_probabilities(lambda x: 0.5, GRID)
    with pytest.raises(ValueError, match="vectorised"):
        transition_matrix(lambda x, s: 0.5, GRID)
    with pytest.raises(ValueError, match="vectorised"):
        transition_matrix(lambda x, s: sps.norm.cdf(s - 0 * s), GRID)   # (N, 1): ignores x
    with pytest.raises(ValueError, match="non-decreasing"):
        cell_probabilities(lambda x: 1 - sps.norm.cdf(x), GRID)
    with pytest.raises(ValueError, match="non-decreasing"):
        transition_matrix(lambda x, s: 2 * sps.norm.cdf(x - s), GRID)
