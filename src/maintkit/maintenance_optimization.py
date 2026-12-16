import warnings

import numpy as np
from scipy.optimize import minimize_scalar


class IntervalReplacement:
    def __init__(   self,
                    dist,
                    cost_of_failure=None,
                    cost_of_pm=None,
                    failure_repair_time=None,
                    pm_repair_time=None):
        
        self.failure_time_distribution = dist
        self.cpm = cost_of_pm
        self.cf = cost_of_failure
        # Accepted and stored but not used by the cost rate yet, which counts
        # only the direct costs. They were previously accepted and silently
        # discarded, so a caller supplying them got no error and no effect.
        self.failure_repair_time = failure_repair_time
        self.pm_repair_time = pm_repair_time
    
    def expected_number_of_failures(self,
                                    T=None,
                                    tol=1e-10,
                                    dt=None):
        r"""Expected cumulative failures on a grid, by the renewal equation.

        Solves :math:`H(t) = F(t) + \int_0^t H(t-u)\,dF(u)` on a uniform grid
        by the usual discrete recursion. First-order accurate in ``dt``: for an
        exponential, where :math:`H(t) = \lambda t` exactly, halving ``dt``
        halves the error.

        Returns ``(time_grid, H)``.
        """
        dist = self.failure_time_distribution

        if T is None:
            # Far enough out to see many failures. Not a multiple of the MTTF:
            # ppf(1-tol) is an extreme quantile of the time to ONE failure.
            T = 10*dist.ppf(1-tol)

        if dt is None:
            dt = dist.ppf(1-tol)/1000 

        time_grid = np.arange(0,T,dt)
        
        DF = np.diff(dist.cdf(time_grid))
        H = np.zeros(len(time_grid))
        for kk,_ in enumerate(time_grid):
            H[kk] = np.sum( (1+H[0:kk])*np.flip(DF[0:kk]) )

        return time_grid,H
    
    def optimal_timing(self,T=None,tol=1e-10,dt=None):
        # The second check tested cpm twice, so a missing cf was never caught
        # here and surfaced later inside the cost arithmetic instead.
        if self.cpm is None:
            raise ValueError("set the cost of preventive maintenance (cpm) before optimising")
        if self.cf is None:
            raise ValueError("set the cost of failure (cf) before optimising")

        t,H = self.expected_number_of_failures(T=T,tol=tol,dt=dt)
        
        H = H[t>0]
        t = t[t>0]
        CR = (self.cpm + self.cf*H)/t
        idx_min = np.argmin(CR)

        return t,CR,idx_min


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
        for name, value in (("cost_of_failure", cost_of_failure),
                            ("cost_of_pm", cost_of_pm)):
            if not value > 0:
                raise ValueError(f"{name} must be positive, got {value}")
        self.failure_process = failure_process
        self.cf = float(cost_of_failure)
        self.cpm = float(cost_of_pm)

    def cost_rate(self, T):
        """Long-run expected cost per unit time for PM interval ``T`` (> 0)."""
        T = np.asarray(T, dtype=float)
        if np.any(T <= 0):
            raise ValueError("T must be positive")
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
        T_max = float(T_max)
        if not T_max > 0:
            raise ValueError(f"T_max must be positive, got {T_max}")
        grid = np.linspace(T_max / n_grid, T_max, n_grid)
        C = self.cost_rate(grid)
        k = int(np.argmin(C))
        if k == n_grid - 1:
            warnings.warn(
                f"cost rate is smallest at T_max={T_max}; no interior optimum "
                "in the range searched", RuntimeWarning, stacklevel=2
            )
            return T_max, float(C[k])
        lo = grid[k - 1] if k > 0 else grid[0] / 2
        hi = grid[k + 1]
        res = minimize_scalar(self.cost_rate, bounds=(lo, hi), method="bounded",
                              options={"xatol": 1e-10 * T_max})
        if res.fun <= C[k]:
            return float(res.x), float(res.fun)
        return float(grid[k]), float(C[k])
