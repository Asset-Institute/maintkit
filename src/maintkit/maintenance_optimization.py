"""Maintenance policies: long-run cost rates and their optimal timing.

Each policy is a renewal-reward model over its PM cycle, so the policy owns the
assumption about what PM does (as good as new) and takes what it needs about
failures from its inputs:

* ``BlockReplacement`` takes a failure *process*, which carries the corrective
  maintenance assumption (``RenewalProcess`` for perfect repair, an NHPP for
  minimal repair).
* ``AgeReplacement`` takes a lifetime *distribution*: every failure triggers a
  replacement, so there is no separate CM assumption to make.
"""
import warnings

import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize_scalar

from maintkit.renewal import RenewalProcess


def _check_costs(cost_of_failure, cost_of_pm):
    for name, value in (("cost_of_failure", cost_of_failure),
                        ("cost_of_pm", cost_of_pm)):
        if not value > 0:
            raise ValueError(f"{name} must be positive, got {value}")
    return float(cost_of_failure), float(cost_of_pm)


def _positive_times(T):
    T = np.asarray(T, dtype=float)
    if np.any(T <= 0):
        raise ValueError("T must be positive")
    return T


def _minimise_cost_rate(cost_rate, T_max, n_grid):
    """Grid search on ``(0, T_max]`` then bounded refinement around the best
    grid point. Cost rates need not be unimodal, so the grid comes first."""
    T_max = float(T_max)
    if not T_max > 0:
        raise ValueError(f"T_max must be positive, got {T_max}")
    grid = np.linspace(T_max / n_grid, T_max, n_grid)
    C = cost_rate(grid)
    k = int(np.argmin(C))
    if k == n_grid - 1:
        warnings.warn(
            f"cost rate is smallest at T_max={T_max}; no interior optimum "
            "in the range searched", RuntimeWarning, stacklevel=3
        )
        return T_max, float(C[k])
    lo = grid[k - 1] if k > 0 else grid[0] / 2
    hi = grid[k + 1]
    res = minimize_scalar(cost_rate, bounds=(lo, hi), method="bounded",
                          options={"xatol": 1e-10 * T_max})
    if res.fun <= C[k]:
        return float(res.x), float(res.fun)
    return float(grid[k]), float(C[k])


class BlockReplacement:
    r"""Preventive replacement at fixed intervals :math:`T, 2T, \dots`.

    Each PM is assumed to make the unit as good as new, so every PM cycle is a
    renewal cycle and the long-run cost rate is

    .. math::
        C(T) = \frac{c_p + c_f\,M(T)}{T},

    where :math:`M(T)` is the expected number of failures in a cycle. What
    corrective maintenance does is captured entirely by ``failure_process``:

    * ``RenewalProcess(dist)``: perfect CM, :math:`M = H` (classical block
      replacement);
    * ``PoissonProcess.from_distribution(dist)`` or any NHPP: minimal CM,
      :math:`M = \Lambda` (periodic replacement with minimal repair).

    Parameters
    ----------
    failure_process
        Any object with a ``mean_cumulative_function(t)`` method.
    cost_of_failure, cost_of_pm : float
        :math:`c_f` and :math:`c_p`. Keyword-only, so they cannot be swapped.
    """

    def __init__(self, failure_process, *, cost_of_failure, cost_of_pm):
        if not callable(getattr(failure_process, "mean_cumulative_function", None)):
            raise TypeError(
                "failure_process needs a mean_cumulative_function(t) method; "
                "for a lifetime distribution use RenewalProcess(dist) (perfect "
                "repair) or PoissonProcess.from_distribution(dist) (minimal repair)"
            )
        self.failure_process = failure_process
        self.cf, self.cpm = _check_costs(cost_of_failure, cost_of_pm)

    def cost_rate(self, T):
        """Long-run expected cost per unit time for PM interval ``T`` (> 0)."""
        T = _positive_times(T)
        M = np.asarray(self.failure_process.mean_cumulative_function(T), dtype=float)
        C = (self.cpm + self.cf * M) / T
        return C.item() if C.ndim == 0 else C

    def optimal_timing(self, T_max, n_grid=1000):
        """Minimise ``cost_rate`` over ``(0, T_max]``.

        A grid search first, because :math:`C(T)` need not be unimodal (the
        renewal function can oscillate), then a bounded scalar refinement
        between the grid neighbours of the best point.

        Returns ``(T_star, cost_rate_at_T_star)``. Warns if the minimum is at
        ``T_max``: then there is no interior optimum in the range searched,
        e.g. because the hazard is not increasing and running to failure is
        cheaper.
        """
        return _minimise_cost_rate(self.cost_rate, T_max, n_grid)


class AgeReplacement:
    r"""Preventive replacement when the unit reaches age :math:`T`, or
    corrective replacement at failure, whichever comes first.

    Every replacement (PM or CM) renews the unit, so a cycle ends at
    :math:`\min(X, T)` and the long-run cost rate is

    .. math::
        C(T) = \frac{c_p R(T) + c_f F(T)}{\int_0^T R(t)\,dt}
             = \frac{c_p R(T) + c_f F(T)}{T R(T) + \bar M(T) F(T)},

    with :math:`\bar M(T) = \mathbb{E}[X \mid X \le T]` (see
    ``truncated_mean``). The two denominators agree for a non-negative
    lifetime. This class uses the first form and integrates :math:`R`
    numerically, so it works for any lifetime with ``cdf`` and ``sf``.

    Parameters
    ----------
    dist : frozen distribution
        The lifetime of a new unit.
    cost_of_failure, cost_of_pm : float
        :math:`c_f` and :math:`c_p`. Keyword-only, so they cannot be swapped.
    """

    def __init__(self, dist, *, cost_of_failure, cost_of_pm):
        for name in ("cdf", "sf"):
            if not callable(getattr(dist, name, None)):
                raise TypeError(f"dist needs a {name} method, e.g. a frozen Weibull")
        self.dist = dist
        self.cf, self.cpm = _check_costs(cost_of_failure, cost_of_pm)

    def expected_cycle_length(self, T):
        r"""Mean time between replacements, :math:`\int_0^T R(t)\,dt`."""
        if np.ndim(T) > 0:
            return np.array([self.expected_cycle_length(t) for t in T])
        if not T > 0:
            raise ValueError("T must be positive")
        return quad(self.dist.sf, 0, T)[0]

    def cost_rate(self, T):
        """Long-run expected cost per unit time for replacement age ``T`` (> 0)."""
        R = self.dist.sf(T)
        F = self.dist.cdf(T)
        return (self.cpm * R + self.cf * F) / self.expected_cycle_length(T)

    def optimal_timing(self, T_max, n_grid=1000):
        """Minimise ``cost_rate`` over ``(0, T_max]``; see
        ``BlockReplacement.optimal_timing``. Returns ``(T_star, C_star)``."""
        return _minimise_cost_rate(self.cost_rate, T_max, n_grid)


class IntervalReplacement:
    """Deprecated: use ``BlockReplacement(RenewalProcess(dist), ...)``.

    Kept so existing code runs unchanged. The renewal function now comes from
    ``RenewalProcess``; the return values of both methods are as before.
    """

    def __init__(self,
                 dist,
                 cost_of_failure=None,
                 cost_of_pm=None,
                 failure_repair_time=None,
                 pm_repair_time=None):
        warnings.warn(
            "IntervalReplacement is deprecated; use "
            "BlockReplacement(RenewalProcess(dist), cost_of_failure=..., "
            "cost_of_pm=...)",
            DeprecationWarning, stacklevel=2,
        )
        self.failure_time_distribution = dist
        self.cpm = cost_of_pm
        self.cf = cost_of_failure
        # Stored but not used by the cost rate, which counts only direct costs.
        self.failure_repair_time = failure_repair_time
        self.pm_repair_time = pm_repair_time

    def expected_number_of_failures(self, T=None, tol=1e-10, dt=None):
        """``(time_grid, H)`` with ``time_grid = arange(0, T, dt)``.

        Defaults as before: ``dt = ppf(1-tol)/1000``, ``T = 10*ppf(1-tol)``.
        """
        dist = self.failure_time_distribution
        if T is None:
            T = 10 * dist.ppf(1 - tol)
        process = RenewalProcess(dist, dt=dt, tol=tol)
        time_grid = np.arange(0, T, process.dt)
        return time_grid, process.mean_cumulative_function(time_grid)

    def optimal_timing(self, T=None, tol=1e-10, dt=None):
        """``(t, CR, idx_min)`` on the renewal grid, as before."""
        if self.cpm is None:
            raise ValueError("set the cost of preventive maintenance (cpm) before optimising")
        if self.cf is None:
            raise ValueError("set the cost of failure (cf) before optimising")
        t, H = self.expected_number_of_failures(T=T, tol=tol, dt=dt)
        H, t = H[t > 0], t[t > 0]
        CR = (self.cpm + self.cf * H) / t
        return t, CR, int(np.argmin(CR))
