"""Finite-state approximations of continuous-state Markov transitions.

A continuous state variable is represented by a grid of points
``s_0 < s_1 < ... < s_{N-1}``. State ``j`` stands for the cell
``(m_{j-1}, m_j]`` between the midpoints ``m_j = (s_j + s_{j+1}) / 2``,
with ``m_{-1} = -inf`` and ``m_{N-1} = inf``: values beyond the grid are
lumped into the end states, so every row of a transition matrix sums to one.
On a uniform grid with spacing ``d`` the cells are ``[s_j - d/2, s_j + d/2)``
up to their boundaries, which make no difference for a continuous
distribution.

A transition kernel, given by its conditional cdf ``F(x | s) = Pr(X' <= x |
X = s)``, becomes the matrix ``P[i, j] = Pr(X' in cell j | X = s_i)``
(:func:`transition_matrix`), ready for
:class:`maintkit.markov_chain.MarkovChain` or as a slice ``P[:, a, :]`` of
an :class:`maintkit.mdp.MDP`. For example:

* an independent increment ``D``: ``lambda x, s: D.cdf(x - s)``;
* a reset to a random level ``L`` whatever the current state:
  ``lambda x, s: L.cdf(x)``;
* a process's own transition law over a step ``dt``:
  ``lambda x, s: process.transition_distribution(x, dt, s)``;
* an autoregressive model: ``lambda x, s: scipy.stats.norm.cdf(x, rho * s, sigma)``.

A kernel that changes with time gives one matrix per time step, which can be
stacked into a :class:`maintkit.time_indexed.TimeIndexed`.
"""
from __future__ import annotations

import numpy as np

__all__ = ["cell_probabilities", "transition_matrix"]


def _midpoints(grid):
    """The checked grid and the ``N - 1`` midpoints between its points."""
    grid = np.asarray(grid, dtype=float)
    if grid.ndim != 1 or grid.size == 0 or not np.all(np.isfinite(grid)) or np.any(np.diff(grid) <= 0):
        raise ValueError("grid must be a non-empty, finite, strictly increasing 1-D array")
    return grid, (grid[:-1] + grid[1:]) / 2


def _cell_masses(F, shape):
    """Difference cdf values ``F`` at the midpoints, shape ``(n, N - 1)``, into cell masses ``(n, N)``."""
    F = np.asarray(F, dtype=float)
    try:
        if F.ndim == 0 or F.shape[-1] != shape[1]:
            raise ValueError
        F = np.broadcast_to(F, shape)
    except ValueError:
        raise ValueError(f"the cdf must be vectorised: got shape {F.shape} where {shape} was expected") from None
    if not np.all((F >= 0) & (F <= 1)) or np.any(np.diff(F, axis=1) < 0):
        raise ValueError("the cdf must be non-decreasing in x with values in [0, 1]")
    n = shape[0]
    return np.diff(np.hstack([np.zeros((n, 1)), F, np.ones((n, 1))]), axis=1)


def cell_probabilities(cdf, grid):
    """Probability that a random variable falls in each cell of ``grid``.

    Parameters
    ----------
    cdf : callable
        Vectorised cumulative distribution function ``F(x) = Pr(X <= x)``,
        e.g. ``scipy.stats.gamma(4, scale=0.001).cdf`` or the ``cdf`` of a
        frozen maintkit distribution.
    grid : array_like (N,)
        Strictly increasing grid points.

    Returns
    -------
    ndarray (N,)
        ``p[j] = Pr(X in cell j)``; sums to one. Use it, for instance, for
        an initial distribution over the states.
    """
    grid, m = _midpoints(grid)
    return _cell_masses(cdf(m), (1, m.size))[0]


def transition_matrix(conditional_cdf, grid):
    """Transition matrix of a continuous-state kernel, approximated on ``grid``.

    ``P[i, j] = F(m_j | s_i) - F(m_{j-1} | s_i) = Pr(X' in cell j | X = s_i)``.

    Parameters
    ----------
    conditional_cdf : callable
        ``F(x, s) = Pr(X' <= x | X = s)``. It is called once, with ``x`` of
        shape ``(1, N - 1)`` (the midpoints) and ``s`` of shape ``(N, 1)``
        (the grid points), and must broadcast them; a result that does not
        depend on ``s`` (shape ``(1, N - 1)``) is allowed.
    grid : array_like (N,)
        Strictly increasing grid points.

    Returns
    -------
    ndarray (N, N)
        Row-stochastic transition matrix.
    """
    grid, m = _midpoints(grid)
    F = conditional_cdf(m[np.newaxis, :], grid[:, np.newaxis])
    return _cell_masses(F, (grid.size, m.size))
