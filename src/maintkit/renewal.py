r"""Renewal processes: failures followed by perfect (as-good-as-new) repair.

The renewal function :math:`H(t) = \mathbb{E}[N(t)]` is the mean cumulative
function of the process. It is a property of the failure-time distribution
*and* the repair assumption, so it lives here rather than on the distribution
or on any maintenance policy.
"""
import numpy as np


class RenewalProcess:
    r"""Ordinary renewal process with inter-arrival distribution ``dist``.

    The renewal function is obtained by solving

    .. math::
        H(t) = F(t) + \int_0^t H(t-u)\,dF(u)

    on a uniform grid of step ``dt`` with the usual discrete recursion, which
    is first-order accurate in ``dt``. The solution is cached and extended
    (by doubling the horizon) whenever a later time is requested; values
    between grid points are linearly interpolated.

    Parameters
    ----------
    dist : frozen distribution
        Anything with a vectorised ``cdf`` and ``ppf`` (e.g. a frozen
        ``Weibull``).
    dt : float, optional
        Grid step. Defaults to ``dist.ppf(1 - tol) / 1000``.
    tol : float, optional
        Only used to set the default ``dt``.

    Notes
    -----
    :math:`H'(t)` is the renewal *density*, not a conditional intensity: the
    intensity of a renewal process depends on the time since the last event.
    That is why this class offers ``mean_cumulative_function`` and not
    ``cumulative_intensity``.
    """

    def __init__(self, dist, *, dt=None, tol=1e-10):
        self.dist = dist
        if dt is None:
            dt = dist.ppf(1 - tol) / 1000
        dt = float(dt)
        if not dt > 0:
            raise ValueError(f"dt must be positive, got {dt}")
        self.dt = dt
        self._time_grid = np.zeros(1)
        self._H = np.zeros(1)

    def _solve(self, horizon):
        n = int(np.ceil(horizon / self.dt)) + 1
        time_grid = np.arange(n) * self.dt
        DF = np.diff(self.dist.cdf(time_grid))
        H = np.zeros(n)
        for kk in range(1, n):
            H[kk] = np.sum((1 + H[0:kk]) * DF[kk - 1::-1])
        self._time_grid, self._H = time_grid, H

    def renewal_function_on_grid(self, horizon):
        """``(time_grid, H)`` on the solver's own grid, covering ``[0, horizon]``."""
        if horizon > self._time_grid[-1]:
            self._solve(horizon)
        keep = self._time_grid <= horizon + 1e-12 * self.dt
        return self._time_grid[keep].copy(), self._H[keep].copy()

    def mean_cumulative_function(self, t):
        r"""Expected number of renewals in :math:`(0, t]`, :math:`H(t)`."""
        t = np.asarray(t, dtype=float)
        if np.any(t < 0):
            raise ValueError("t must be non-negative")
        t_max = float(np.max(t)) if t.size else 0.0
        if t_max > self._time_grid[-1]:
            self._solve(max(t_max, 2 * self._time_grid[-1]))
        H = np.interp(t, self._time_grid, self._H)
        return H.item() if H.ndim == 0 else H
