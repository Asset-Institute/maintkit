r"""Gamma processes for monotone degradation.

A gamma process with shape function :math:`v(t;\alpha)` and scale
:math:`\theta` has independent increments

.. math::
    X(t_0 + w) - X(t_0) \sim \mathrm{Gamma}\big(v(t_0+w) - v(t_0),\ \theta\big),

with :math:`v(0) = 0` and :math:`v` non-decreasing. The rate is
:math:`\beta = 1/\theta`; it is available as the ``beta`` property, but the
model is stored, fitted and reported in terms of the scale ``theta``.

Classes
-------
GammaProcess
    Base class. Everything is implemented here in terms of :meth:`shape`;
    subclasses supply only the shape function (as ``PoissonProcess``
    subclasses supply only the intensity).
HomogeneousGammaProcess
    :math:`v(t) = a t`. Increments depend only on the window length, so the
    transition kernel is stationary. Fitted by a one-dimensional profile
    likelihood with an analytic score.
PowerLawGammaProcess
    :math:`v(t) = a t^{b}`, the usual non-stationary model.
CustomGammaProcess
    A user-supplied shape function ``f(t, *alpha)``.

Time arguments follow ``PoissonProcess.reliability(w, t0)``: ``w`` is a
window length measured forward from the age ``t0``.
"""
import inspect

import numpy as np
import scipy.optimize as opt
import scipy.special as spec
import scipy.stats as sps

from maintkit.inference import fit_mle, result_at
from maintkit.transforms import Composite, Log
from maintkit.utilities import _ensure_list

__all__ = [
    "GammaProcess",
    "HomogeneousGammaProcess",
    "PowerLawGammaProcess",
    "CustomGammaProcess",
]

_TYPES = ("pdf", "logpdf", "cdf", "sf")


class GammaProcess:
    """Gamma process with shape function ``v(t; alpha)`` and scale ``theta``.

    Subclasses implement :meth:`_shape` and set :attr:`shape_parameter_names`.
    Optionally they implement :meth:`_shape_jacobian`, which enables the
    analytic gradient in :meth:`nnlf_gradient` and in :meth:`fit`.

    Parameters
    ----------
    alpha : array_like, optional
        Shape-function parameters, one per entry of
        :attr:`shape_parameter_names`.
    theta : float, optional
        Scale of the increments. Give this or ``beta``, not both.
    beta : float, optional
        Rate of the increments, ``1/theta``.
    """

    #: Names of the shape-function parameters, in the order of ``alpha``.
    shape_parameter_names = ()

    #: Floor applied to increments before evaluating the density. The gamma
    #: density is 0 or infinite at exactly zero, which would send the whole
    #: log-likelihood to +-inf and strand the optimiser at its starting point.
    #: Zero increments are ordinary observations -- no measurable degradation
    #: between visits, or an underflow when the shape is small -- so they are
    #: floored rather than dropped.
    increment_floor = 1e-12

    def __init__(self, alpha=None, theta=None, *, beta=None):
        if theta is not None and beta is not None:
            raise ValueError("give theta (scale) or beta (rate), not both")
        self.alpha = None if alpha is None else np.atleast_1d(np.asarray(alpha, dtype=float))
        if self.alpha is not None and self.alpha.size != self.n_alpha:
            raise ValueError(
                f"{type(self).__name__} has {self.n_alpha} shape parameter(s) "
                f"{self.shape_parameter_names}, got {self.alpha.size}"
            )
        self.theta = theta
        if beta is not None:
            self.beta = beta
        self.parameter_source = "specified"
        self.parameter_covariance = None

    def __repr__(self):
        alpha = None if self.alpha is None else self.alpha.tolist()
        return f"{type(self).__name__}(alpha={alpha}, theta={self.theta})"

    # ------------------------------------------------------------ parameters
    @property
    def n_alpha(self):
        return len(self.shape_parameter_names)

    @property
    def parameter_names(self):
        """Names in fit order: shape parameters, then ``theta``."""
        return tuple(self.shape_parameter_names) + ("theta",)

    @property
    def parameter_transform(self):
        """Every parameter is positive, so all are fitted on the log scale."""
        return Composite([Log()] * (self.n_alpha + 1))

    @property
    def beta(self):
        """Rate of the increments, ``1/theta``."""
        return None if self.theta is None else 1.0 / self.theta

    @beta.setter
    def beta(self, value):
        self.theta = None if value is None else 1.0 / value

    def _resolve(self, alpha=None, theta=None):
        alpha = self.alpha if alpha is None else np.atleast_1d(np.asarray(alpha, dtype=float))
        theta = self.theta if theta is None else theta
        if alpha is None:
            raise ValueError("alpha is not set; pass it, set it on the model, or estimate it with fit")
        if theta is None:
            raise ValueError("theta is not set; pass it, set it on the model, or estimate it with fit")
        return alpha, float(theta)

    # ---------------------------------------------------------- shape function
    def _shape(self, t, alpha):
        """v(t; alpha), vectorised over ``t``. Defined by subclasses."""
        raise NotImplementedError("the shape function must be defined via subclassing")

    def _shape_jacobian(self, t, alpha):
        """dv/dalpha, shape ``t.shape + (n_alpha,)``, or None if unavailable."""
        return None

    def shape(self, t, alpha=None):
        """Evaluate v(t; alpha), defaulting to the model's alpha.

        Alpha is an argument so the likelihood can try a parameter without
        writing it to the object.
        """
        alpha = self.alpha if alpha is None else np.atleast_1d(np.asarray(alpha, dtype=float))
        if alpha is None:
            raise ValueError("alpha is not set; pass it, set it on the model, or estimate it with fit")
        return np.asarray(self._shape(np.asarray(t, dtype=float), alpha), dtype=float)

    def increment_shape(self, w, t0=0.0, alpha=None):
        """Shape of the increment over ``(t0, t0 + w]``: v(t0+w) - v(t0)."""
        t0 = np.asarray(t0, dtype=float)
        return self.shape(t0 + np.asarray(w, dtype=float), alpha) - self.shape(t0, alpha)

    # ------------------------------------------------------ distributions
    def increment_distribution(self, w, t0=0.0):
        """Frozen ``scipy.stats.gamma`` of X(t0 + w) - X(t0)."""
        alpha, theta = self._resolve()
        return sps.gamma(self.increment_shape(w, t0, alpha), scale=theta)

    def mean(self, w, x0=0.0, t0=0.0):
        """E[X(t0 + w) | X(t0) = x0]."""
        alpha, theta = self._resolve()
        return x0 + theta * self.increment_shape(w, t0, alpha)

    def variance(self, w, t0=0.0):
        """Var[X(t0 + w) | X(t0)]."""
        alpha, theta = self._resolve()
        return theta**2 * self.increment_shape(w, t0, alpha)

    def transition_distribution(self, x, w, x0=0.0, t0=0.0, type="cdf", *,
                                alpha=None, theta=None):
        """pdf, logpdf, cdf or sf of X(t0 + w) at ``x``, given X(t0) = x0.

        For a non-homogeneous process the answer depends on the age ``t0``;
        for :class:`HomogeneousGammaProcess` it does not. Arguments broadcast.
        """
        kind = type.lower()
        if kind not in _TYPES:
            raise ValueError(f"type must be one of {', '.join(_TYPES)}; got {type!r}")
        alpha, theta = self._resolve(alpha, theta)
        k = self.increment_shape(w, t0, alpha)
        return getattr(sps.gamma, kind)(x, k, scale=theta, loc=x0)

    def first_passage_cdf(self, threshold, w, x0=0.0, t0=0.0):
        """P(the process reaches ``threshold`` within ``w`` of age ``t0``).

        The paths are non-decreasing, so this is P(X(t0 + w) >= threshold),
        the regularised upper incomplete gamma function
        Q(v(t0+w) - v(t0), (threshold - x0)/theta). Equal to 1 when x0 is
        already at or above the threshold.
        """
        return self.transition_distribution(threshold, w, x0, t0, type="sf")

    def simulate(self, times, initial=0.0, num_samples=1, random_state=None):
        """Simulate paths on ``times``; returns a ``(num_samples, len(times))`` array.

        The paths start at ``initial`` at ``times[0]``, which is taken as the
        age of the unit, so a non-homogeneous process is simulated from that
        age rather than from zero.
        """
        alpha, theta = self._resolve()
        times = np.asarray(times, dtype=float)
        if times.ndim != 1 or np.any(np.diff(times) <= 0):
            raise ValueError("times must be a strictly increasing 1-D sequence")
        rng = np.random.default_rng(random_state)
        k = np.diff(self.shape(times, alpha))
        dx = rng.gamma(k, theta, size=(num_samples, k.size))
        x = np.zeros((num_samples, times.size))
        x[:, 1:] = np.cumsum(dx, axis=1)
        return initial + x

    # ------------------------------------------------------------- data
    @classmethod
    def _check_runs(cls, t, x):
        """Normalise to lists of runs and check they are usable.

        Each run needs at least two observations, strictly increasing times,
        and non-decreasing states: a gamma process cannot decrease, so a drop
        is a likelihood of zero rather than something to floor away.
        """
        t = _ensure_list(t)
        x = _ensure_list(x)
        if len(t) != len(x):
            raise ValueError(
                f"t has {len(t)} run(s) but x has {len(x)}; each run of "
                "observations needs its own times"
            )
        for m, (run_t, run_x) in enumerate(zip(t, x)):
            if len(run_t) != len(run_x):
                raise ValueError(f"run {m} has {len(run_t)} times but {len(run_x)} observations")
            if len(run_t) < 2:
                raise ValueError(f"run {m} has fewer than two observations, so it contains no increment to fit")
            if np.any(np.diff(np.asarray(run_t, dtype=float)) <= 0):
                raise ValueError(f"run {m} has times that are not strictly increasing")
            drops = np.diff(np.asarray(run_x, dtype=float))
            if np.any(drops < 0):
                raise ValueError(
                    f"run {m} decreases by up to {-drops.min():.6g}; gamma process "
                    "paths are non-decreasing, so this run cannot have come from "
                    "the model (measurement noise needs a different model)"
                )
        return t, x

    @staticmethod
    def _increments(t, x):
        """Flatten every run to (t_start, t_end, dx) arrays.

        Runs may have different lengths and different inspection times.
        """
        t0, t1, dx = [], [], []
        for run_t, run_x in zip(t, x):
            run_t = np.asarray(run_t, dtype=float)
            run_x = np.asarray(run_x, dtype=float)
            t0.append(run_t[:-1])
            t1.append(run_t[1:])
            dx.append(np.diff(run_x))
        return np.concatenate(t0), np.concatenate(t1), np.concatenate(dx)

    @staticmethod
    def _moment_estimates(dt, dx):
        r"""Moment estimates of the rate of mean and the scale.

        With :math:`E[\Delta x] = \mu\Delta t` and
        :math:`\mathrm{Var}[\Delta x] = \sigma^2\Delta t`, where
        :math:`\mu = a\theta` and :math:`\sigma^2 = a\theta^2`, and
        :math:`T = \sum\Delta t`:

        .. math::
            \hat\mu = \frac{\sum\Delta x}{T}, \qquad
            \hat\sigma^2 = \frac{\sum(\Delta x - \hat\mu\Delta t)^2}
                                {T - \sum\Delta t^2/T},

        the denominator making :math:`\hat\sigma^2` unbiased for unequal
        intervals. Then :math:`\hat\theta = \hat\sigma^2/\hat\mu` and
        :math:`\hat a = \hat\mu/\hat\theta`.

        Returns ``(a, theta)``. Falls back to ``theta = mu`` (``a = 1``) when
        the variance cannot be estimated.
        """
        T = dt.sum()
        mu = max(dx.sum() / T, np.finfo(float).tiny)
        denominator = T - np.sum(dt**2) / T
        sigma2 = np.sum((dx - mu * dt) ** 2) / denominator if denominator > 0 else 0.0
        theta = sigma2 / mu if sigma2 > 0 else mu
        return mu / theta, theta

    def _starting_values(self, t0, t1, dx):
        """``[alpha..., theta]``: ones for alpha, the moment estimate for theta."""
        _, theta = self._moment_estimates(t1 - t0, dx)
        return np.append(np.ones(self.n_alpha), theta)

    # ------------------------------------------------------- likelihood
    def _split(self, p):
        p = np.asarray(p, dtype=float)
        return p[:self.n_alpha], float(p[self.n_alpha])

    def _nnlf_increments(self, p, t0, t1, dx):
        alpha, theta = self._split(p)
        if not theta > 0:
            return np.inf
        k = self.shape(t1, alpha) - self.shape(t0, alpha)
        if np.any(~(k > 0)):
            return np.inf
        dx = np.maximum(dx, self.increment_floor)
        nnlf = -np.sum(sps.gamma.logpdf(dx, k, scale=theta))
        return nnlf if np.isfinite(nnlf) else np.inf

    def _nnlf_gradient_increments(self, p, t0, t1, dx):
        alpha, theta = self._split(p)
        J1 = self._shape_jacobian(t1, alpha)
        if J1 is None:
            raise NotImplementedError(
                f"{type(self).__name__} does not define _shape_jacobian, so it has no analytic gradient"
            )
        dk = J1 - self._shape_jacobian(t0, alpha)                   # (n, n_alpha)
        k = self.shape(t1, alpha) - self.shape(t0, alpha)
        dx = np.maximum(dx, self.increment_floor)
        dl_dk = np.log(dx) - spec.digamma(k) - np.log(theta)
        dl_dalpha = dl_dk @ dk
        dl_dtheta = np.sum(dx) / theta**2 - np.sum(k) / theta
        return -np.append(dl_dalpha, dl_dtheta)

    def nnlf(self, p, t, x):
        """Negative log-likelihood at ``p = [alpha..., theta]``.

        ``t`` and ``x`` are lists of runs (a flat list is one run); runs may
        differ in length. Increments are independent, so the log-likelihood is
        the sum of increment log-densities over every step of every run.
        Increments are floored at :attr:`increment_floor`.

        Returns ``inf`` for a parameter the model cannot produce.
        """
        t, x = self._check_runs(t, x)
        return self._nnlf_increments(p, *self._increments(t, x))

    def nnlf_gradient(self, p, t, x):
        r"""Analytic gradient of :meth:`nnlf` in the natural parameters.

        With :math:`k_i = v(t_{1i}) - v(t_{0i})`,

        .. math::
            \frac{\partial\ell}{\partial\alpha} = \sum_i
                \big[\log\Delta x_i - \psi(k_i) - \log\theta\big]
                \frac{\partial k_i}{\partial\alpha}, \qquad
            \frac{\partial\ell}{\partial\theta} =
                \frac{\sum\Delta x_i}{\theta^{2}} - \frac{\sum k_i}{\theta}.

        Needs :meth:`_shape_jacobian`.
        """
        t, x = self._check_runs(t, x)
        return self._nnlf_gradient_increments(p, *self._increments(t, x))

    def _has_gradient(self):
        return self._shape_jacobian(np.zeros(1), np.ones(self.n_alpha)) is not None

    def _store(self, result):
        self.alpha = np.asarray(result.params[:self.n_alpha], dtype=float)
        self.theta = float(result.params[self.n_alpha])
        self.parameter_source = "estimated"
        self.parameter_covariance = result.cov

    def fit(self, t, x, p0=None, *, inplace=False, alpha=0.05, ndt_kwds=None,
            optimizer_kwds=None, ci_method="transformed"):
        """Fit ``[alpha..., theta]`` by maximum likelihood.

        Parameters
        ----------
        t, x : list of lists
            Inspection times and states, one list per run. A flat list is one
            run. Runs may differ in length.
        p0 : array_like, optional
            Starting values ``[alpha..., theta]``. Defaults to
            :meth:`_starting_values`.
        inplace : bool
            Also write the estimates onto the model.
        alpha : float
            Significance level of the intervals (not the shape parameters).

        Returns
        -------
        FitResult
        """
        t, x = self._check_runs(t, x)
        inc = self._increments(t, x)
        p0 = self._starting_values(*inc) if p0 is None else np.asarray(p0, dtype=float).ravel()
        gradient = (lambda p: self._nnlf_gradient_increments(p, *inc)) if self._has_gradient() else None

        result = fit_mle(
            lambda p: self._nnlf_increments(p, *inc),
            p0,
            gradient=gradient,
            transform=self.parameter_transform,
            alpha=alpha,
            names=self.parameter_names,
            ndt_kwds=ndt_kwds,
            optimizer_kwds=optimizer_kwds,
            ci_method=ci_method,
        )
        if inplace:
            self._store(result)
        return result


class HomogeneousGammaProcess(GammaProcess):
    r"""Stationary gamma process, :math:`v(t) = a t`.

    The increment over any window of length ``w`` is Gamma(a w, theta)
    whatever the age, so ``transition_distribution`` does not depend on
    ``t0``. Mean and variance grow at
    the constant rates :math:`a\theta` and :math:`a\theta^2`.
    """

    shape_parameter_names = ("a",)

    #: Upper limit of the bracket search for ``a``. A root beyond this means
    #: every increment is (nearly) proportional to its interval, i.e. the data
    #: look deterministic.
    _MAX_A_FACTOR = 1e8

    def __init__(self, a=None, theta=None, *, beta=None):
        super().__init__(None if a is None else [a], theta, beta=beta)

    @property
    def a(self):
        return None if self.alpha is None else float(self.alpha[0])

    @a.setter
    def a(self, value):
        self.alpha = None if value is None else np.atleast_1d(float(value))

    def _shape(self, t, alpha):
        return alpha[0] * t

    def _shape_jacobian(self, t, alpha):
        return np.asarray(t, dtype=float)[..., None]

    @property
    def mean_rate(self):
        """d/dt E[X(t)] = a*theta."""
        a, theta = self._resolve()
        return float(a[0] * theta)

    @property
    def variance_rate(self):
        """d/dt Var[X(t)] = a*theta**2."""
        a, theta = self._resolve()
        return float(a[0] * theta**2)

    def _starting_values(self, t0, t1, dx):
        return np.array(self._moment_estimates(t1 - t0, dx))

    @staticmethod
    def _profile_score(a, dt, log_dx, T, S):
        r"""Score in :math:`a` after substituting :math:`\hat\theta(a) = S/(aT)`.

        .. math::
            g(a) = \sum_i \Delta t_i\big[\log\Delta x_i - \psi(a\Delta t_i)\big]
                   - T\log\frac{S}{aT}.
        """
        return np.sum(dt * (log_dx - spec.digamma(a * dt))) - T * np.log(S / (a * T))

    def _profile_mle(self, t0, t1, dx):
        r"""MLE of ``(a, theta)`` by a one-dimensional root search.

        :math:`g(a)\to+\infty` as :math:`a\to0^+`. As :math:`a\to\infty`,
        :math:`g(a)\to\sum\Delta t_i\log(\Delta x_i/\Delta t_i) - T\log(S/T)`,
        which is negative by Jensen's inequality unless every increment is
        proportional to its interval. So a bracket exists for any data with
        some spread.
        """
        dt = t1 - t0
        dx = np.maximum(dx, self.increment_floor)
        T, S, log_dx = dt.sum(), dx.sum(), np.log(dx)

        def g(a):
            return self._profile_score(a, dt, log_dx, T, S)

        a0, _ = self._moment_estimates(dt, dx)
        lo = hi = a0
        while g(lo) < 0:
            lo /= 2.0
        while g(hi) > 0:
            hi *= 2.0
            if hi > self._MAX_A_FACTOR * a0:
                raise ValueError(
                    "the likelihood has no interior maximum in a: the increments "
                    "are proportional to their intervals, so the data look "
                    "deterministic"
                )
        a_hat = opt.brentq(g, lo, hi, xtol=1e-14 * hi, rtol=1e-14)
        return np.array([a_hat, S / (a_hat * T)])

    def fit(self, t, x, p0=None, *, method="profile", inplace=False, alpha=0.05,
            ndt_kwds=None, optimizer_kwds=None, ci_method="transformed"):
        """Fit ``(a, theta)`` by maximum likelihood.

        ``method="profile"`` (default) solves the profile score for ``a`` and
        sets ``theta = sum(dx) / (a * sum(dt))``; only the Hessian is
        numerical, for the standard errors. ``method="numerical"`` runs the
        general optimiser of :meth:`GammaProcess.fit` from ``p0``.
        """
        if method == "numerical":
            return super().fit(t, x, p0, inplace=inplace, alpha=alpha, ndt_kwds=ndt_kwds,
                               optimizer_kwds=optimizer_kwds, ci_method=ci_method)
        if method != "profile":
            raise ValueError(f"method must be 'profile' or 'numerical', got {method!r}")

        t, x = self._check_runs(t, x)
        inc = self._increments(t, x)
        result = result_at(
            lambda p: self._nnlf_increments(p, *inc),
            self._profile_mle(*inc),
            transform=self.parameter_transform,
            alpha=alpha,
            names=self.parameter_names,
            ndt_kwds=ndt_kwds,
            ci_method=ci_method,
            message="profile-likelihood estimate",
        )
        if inplace:
            self._store(result)
        return result


class PowerLawGammaProcess(GammaProcess):
    r"""Gamma process with :math:`v(t) = a t^{b}`.

    ``b > 1`` gives accelerating wear, ``b < 1`` decelerating, and ``b = 1``
    is :class:`HomogeneousGammaProcess`.
    """

    shape_parameter_names = ("a", "b")

    def __init__(self, a=None, b=None, theta=None, *, beta=None):
        if (a is None) != (b is None):
            raise ValueError("give both a and b, or neither")
        super().__init__(None if a is None else [a, b], theta, beta=beta)

    def _shape(self, t, alpha):
        a, b = alpha
        return a * t**b

    def _shape_jacobian(self, t, alpha):
        a, b = alpha
        t = np.asarray(t, dtype=float)
        tb = t**b
        with np.errstate(divide="ignore", invalid="ignore"):
            t_log_t = np.where(t > 0, tb * np.log(np.where(t > 0, t, 1.0)), 0.0)
        return np.stack([tb, a * t_log_t], axis=-1)

    def _starting_values(self, t0, t1, dx):
        """The homogeneous moment estimates, with ``b = 1``."""
        a, theta = self._moment_estimates(t1 - t0, dx)
        return np.array([a, 1.0, theta])


class CustomGammaProcess(GammaProcess):
    """Gamma process with a user-supplied shape function ``f(t, *alpha)``.

    Parameters
    ----------
    shape_function : callable
        ``f(t, *alpha)``, vectorised over ``t``, with ``f(0) = 0`` and
        strictly increasing in ``t``.
    alpha, theta, beta
        As for :class:`GammaProcess`.
    names : sequence of str, optional
        Names of the shape parameters. Required when ``f`` takes ``*alpha``;
        otherwise read from its signature.
    jacobian : callable, optional
        ``jacobian(t, *alpha)`` returning ``t.shape + (n_alpha,)``; enables the
        analytic gradient.
    validate : bool
        Check the gamma-process requirements on ``f`` at construction.
    """

    def __init__(self, shape_function, alpha=None, theta=None, *, beta=None,
                 names=None, jacobian=None, validate=True):
        if not callable(shape_function):
            raise TypeError(
                f"shape_function must be callable f(t, *alpha), got {type(shape_function).__name__}"
            )
        if names is None:
            parameters = list(inspect.signature(shape_function).parameters.values())
            if any(p.kind is p.VAR_POSITIONAL for p in parameters):
                raise ValueError("shape_function takes *alpha, so pass names=(...) to say how many parameters it has")
            names = tuple(p.name for p in parameters[1:])
        self.shape_parameter_names = tuple(names)
        self._function = shape_function
        self._jacobian = jacobian
        super().__init__(alpha, theta, beta=beta)
        if validate:
            self._validate()

    def _shape(self, t, alpha):
        return self._function(t, *alpha)

    def _shape_jacobian(self, t, alpha):
        if self._jacobian is None:
            return None
        return np.asarray(self._jacobian(np.asarray(t, dtype=float), *alpha), dtype=float)

    def _validate(self):
        """f(0) = 0, strictly increasing, finite, vectorised over t."""
        t = np.concatenate(([0.0], np.logspace(-4, 1, 40)))
        alpha = np.ones(self.n_alpha) if self.alpha is None else self.alpha
        v = np.asarray(self._function(t, *alpha), dtype=float)
        if v.shape != t.shape:
            raise ValueError(f"shape_function must be vectorised over t: got shape {v.shape} for {t.shape} times")
        if not np.all(np.isfinite(v)):
            raise ValueError(f"shape_function is not finite at alpha={alpha}, first at t={t[~np.isfinite(v)][0]:g}")
        if abs(v[0]) > 1e-12:
            raise ValueError(f"a gamma process needs f(0)=0, got {v[0]:g} at alpha={alpha}")
        if np.any(np.diff(v) <= 0):
            raise ValueError(
                f"shape_function must be strictly increasing in t at alpha={alpha}, "
                "or increments have a non-positive shape"
            )
