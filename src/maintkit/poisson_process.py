from scipy import stats as stats
from scipy import optimize as opt
from scipy.integrate import quad
import copy

import numpy as np
import numdifftools as ndt
from maintkit.inference import fit_mle, result_at
from maintkit.transforms import Log

def _check_list_of_lists(values,name):
    """One list per asset, each holding that asset's values."""
    if not isinstance(values,list):
        raise TypeError(
            f"{name} must be a list of lists, one per asset, got "
            f"{type(values).__name__}"
        )
    if len(values) == 0:
        raise ValueError(f"{name} is empty, so there is no data to fit")
    bad = [i for i,v in enumerate(values) if not isinstance(v,list)]
    if bad:
        raise TypeError(
            f"{name} must be a list of lists, one per asset; entries "
            f"{bad} are not lists"
        )


class PoissonProcess:

    #: Transform used when fitting. Both power-law parameters are positive.
    parameter_transform = Log()

    #: Parameter names, used only for FitResult.summary().
    parameter_names = None

    def __init__(self,parameters):
        self.parameters = parameters
    
    def intensity(self,t):
        """Intensity at ``t``, using the model's current parameters.

        Subclasses define this and nothing else about the parameters. The
        likelihood evaluates a trial point on a copy of the model rather than
        passing parameters in, so this stays a one-argument method.
        """
        raise NotImplementedError("Intensity must be defined via subclassing.")

    def _with_parameters(self,parameters):
        """A shallow copy of the model carrying ``parameters``.

        nnlf used to assign the trial point to ``self.parameters`` and restore
        it afterwards, which left the model holding trial values if anything
        raised in between. Evaluating on a copy avoids that without making
        every subclass accept a parameter argument in ``intensity`` -- that
        would push the cost of an internal problem onto everyone extending the
        class, and subclassing to supply an intensity is the intended use.
        """
        clone = copy.copy(self)
        clone.parameters = parameters
        return clone

    def random_counts(self,t,s=0,size=1):
        if s != min(t):
            t = np.insert(t,0,s)

        dN = np.zeros((size,len(t)))
        for ii,tii in enumerate(t):
            if ii > 0:
                M = self.cumulative_intensity(t[ii],t0=t[ii-1])
                dN[:,ii] = stats.poisson.rvs(M,size=size)
        
        return np.cumsum(dN,axis=1)

    def cumulative_intensity(self,t1,t0=0):
        t1 = np.atleast_1d(t1)
        t0 = np.atleast_1d(t0)
        if t0.size == 1:
            t0 = np.full(t1.shape, t0.item())
        elif t0.size != t1.size:
            raise ValueError("t0 must be a scalar or the same length as t1")

        LAMBDA = [quad(self.intensity, t0[ii], t1[ii])[0]
                  for ii in range(t1.size)]
        return LAMBDA

    def log_intensity(self,t):
        return np.log(self.intensity(t))

    def mean_cumulative_function(self,t):
        r"""Expected number of events in :math:`(0, t]`.

        For a Poisson process this is the cumulative intensity
        :math:`\Lambda(t)`. The name is shared with ``RenewalProcess`` so that
        maintenance policies can take either kind of process.
        """
        t_arr = np.asarray(t,dtype=float)
        M = np.asarray(
            self.cumulative_intensity(t_arr.ravel()),dtype=float
        ).reshape(t_arr.shape)
        return M.item() if M.ndim == 0 else M

    @classmethod
    def from_distribution(cls,dist):
        r"""NHPP of failures under minimal repair for lifetime ``dist``.

        Minimal repair returns the unit to the state just before failure, so
        failures form an NHPP whose intensity is the hazard of ``dist`` and
        whose cumulative intensity is :math:`\Lambda(t) = -\ln R(t)`.
        """
        return _MinimalRepairProcess(dist)

    def reliability(self,w,t0=0):
        r"""Probability of no event in :math:`(t_0,\,t_0+w]`.

        .. math::
            R(w \mid t_0) = \exp\{-[\Lambda(t_0+w) - \Lambda(t_0)]\}

        Which is the probability of survival for the next w time units from
        the calendar age :math:`t_0`.

        Parameters
        ----------
        w : array_like
            Length of the window, measured forward from ``t0``.
        t0 : array_like, optional
            Start of the window; scalar, or the same length as ``w``. Defaults
            to 0, giving the unconditional survival of the first event.

        Returns
        -------
        float or ndarray
            Shaped like ``t0 + w``, so scalar arguments give back a scalar.
        """
        w = np.asarray(w,dtype=float)
        t0 = np.asarray(t0,dtype=float)
        if np.any(w < 0):
            raise ValueError("w must be non-negative")
        end = t0 + w
        LAMBDA = np.asarray(
            self.cumulative_intensity(end,t0=t0),dtype=float
        ).reshape(end.shape)
        R = np.exp(-LAMBDA)
        return R.item() if R.ndim == 0 else R # convert to float if scalar

    def pdf(self,t,t_previous=0):
        """Density of the next event time ``t``, given the process is at
        ``t_previous`` with no event since."""
        return self.intensity(t)*self.reliability(t-t_previous,t0=t_previous)
    
    def nnlf(self,p,event_times,truncation_times=None):
        # event_times[asset][failure time index], truncation_time=None means that last index is a failure.

        # turn into a list if tim is a numpy array. Lists are preferred
        # since they can be ragged and have different numbers of event times. 
        if isinstance(event_times,np.ndarray):
            event_times = event_times.tolist()

        # check for valid truncation time
        if truncation_times is not None:
            for m,_ in enumerate(event_times):
                if len(event_times[m]) > 0 and truncation_times[m] is not None:
                    if not truncation_times[m] > max(event_times[m]):
                        raise ValueError("Invalid truncation time for asset "+str(m))

        model = self._with_parameters(p)

        like = 0
        for m,_ in enumerate(event_times):
            for f in event_times[m]:
                like += model.log_intensity(f)

            if truncation_times is not None and truncation_times[m] is not None:
                T = truncation_times[m]
                like += -np.sum(model.cumulative_intensity(T,t0=0))

        return -like

    def fit(self,event_times,p0,truncation_times=None,*,alpha=0.05,
            ndt_kwds=None,optimizer_kwds=None,ci_method="transformed",
            use_analytic_gradient=True):
        """Fit the process by maximum likelihood.

        Parameters
        ----------
        event_times : list of lists, or 2D ndarray
            ``event_times[asset][k]`` is the k-th event time for that asset.
            A ragged list is preferred, since assets rarely have equal counts.
        p0 : array_like
            Starting values, in natural parameters.
        truncation_times : list, optional
            End of observation per asset. ``None`` -- for the whole argument or
            for an individual asset -- means that asset contributes no
            compensator term, i.e. its last event is a failure rather than the
            end of observation.
        alpha : float
            Significance level; 0.05 gives 95% intervals.
        ci_method : {'transformed', 'natural'}
            'transformed' (default) matches what this module already did:
            intervals built on the log scale and mapped back.
        use_analytic_gradient : bool
            Use the subclass's ``nnlf_gradient`` when it defines one.

        Returns
        -------
        FitResult
        """
        event_times = self._validate_event_times(event_times)

        score = getattr(self, "nnlf_gradient", None) if use_analytic_gradient else None
        gradient = (
            (lambda p: score(p,event_times,truncation_times))
            if score is not None else None
        )

        return fit_mle(
            lambda p: self.nnlf(p,event_times,truncation_times=truncation_times),
            p0,
            gradient=gradient,
            transform=self.parameter_transform,
            alpha=alpha,
            names=self.parameter_names,
            optimizer_kwds=optimizer_kwds,
            ndt_kwds=ndt_kwds,
            ci_method=ci_method,
        )

    def nnlf_interval(self,p,ni,ins,cumulative=False):
        
        _check_list_of_lists(ni,"number of events")
        _check_list_of_lists(ins,"inspections")
        
        model = self._with_parameters(p)

        loglike = 0
        for m in range(len(ni)):
            # difference to obtain number of arrivals in the time interval since last inspection
            if cumulative:
                nim = np.diff(ni[m])
            else:
                nim = ni[m]
        
            if len(nim)>0: # otherwise there is no data :(
                inspec_m = np.array(ins[m])
                LAMBDA = model.cumulative_intensity(inspec_m[1::],t0=inspec_m[0:-1])
                for ii,nimii in enumerate(nim):
                    loglike += stats.poisson(mu=LAMBDA[ii]).logpmf(nimii)

        return -loglike
    
    def fit_interval(self,ni,ins,p0,cumulative=False,*,alpha=0.05,
                     ndt_kwds=None,optimizer_kwds=None,ci_method="transformed"):
        """Fit from interval counts rather than exact event times.

        Parameters
        ----------
        ni : list of lists
            Number of events observed in each inter-inspection interval.
        ins : list of lists
            Inspection times per asset; ``len(ins[m]) == len(ni[m]) + 1``.
        p0 : array_like
            Starting values, in natural parameters.
        cumulative : bool
            True if ``ni`` holds cumulative counts rather than per-interval
            counts.
        alpha : float
            Significance level; 0.05 gives 95% intervals.

        Returns
        -------
        FitResult
            Confidence intervals and covariance are always computed; the
            previous ``estimate_ci`` flag has been removed, since it returned
            a result whose ``ci`` and ``cov`` were arrays of nan with an
            inconsistent shape.
        """
        return fit_mle(
            lambda p: self.nnlf_interval(p,ni,ins,cumulative=cumulative),
            p0,
            transform=self.parameter_transform,
            alpha=alpha,
            names=self.parameter_names,
            optimizer_kwds=optimizer_kwds,
            ndt_kwds=ndt_kwds,
            ci_method=ci_method,
        )

    @staticmethod
    def _validate_event_times(event_times):
        """Normalise event times to a list of lists.

        Raises rather than asserts: assertions are stripped under ``python -O``,
        which would turn a clear message into an obscure failure later.
        """
        if isinstance(event_times,np.ndarray):
            return [event_times[m,:].tolist() for m in range(event_times.shape[0])]
        if isinstance(event_times,list):
            if not all(isinstance(e,(list,np.ndarray)) for e in event_times):
                raise TypeError(
                    "event_times must be a list of lists (one list of event "
                    "times per asset) or a 2D numpy array"
                )
            return [list(e) for e in event_times]
        raise TypeError(
            "event_times must be a list of lists or a 2D numpy array, got "
            f"{type(event_times).__name__}"
        )

    @staticmethod
    def _resolve_truncation_times(event_times, truncation_times):
        """Per-asset end of observation, defaulting to the last observed event."""
        tau = []
        for m, events in enumerate(event_times):
            if truncation_times is None:
                if not events:
                    raise ValueError(
                        f"asset {m} has no events and no truncation time, so "
                        "its observation window is undefined"
                    )
                tau.append(max(events))
            else:
                T = truncation_times[m]
                if events and not T > max(events):
                    raise ValueError(
                        f"Invalid truncation time for asset {m}: {T} is not "
                        f"after its last event {max(events)}"
                    )
                tau.append(T)
        return tau


class HomogeneousPoissonProcess(PoissonProcess):
    r"""Poisson process with constant intensity :math:`\lambda`.

    Interarrival times are iid exponential with mean :math:`1/\lambda`, and
    the number of events in any window of length ``w`` is
    Poisson(:math:`\lambda w`) whatever its start, so ``reliability(w, t0)``
    does not depend on ``t0``. It is :class:`PowerLawNHPP` with ``b = 1`` and
    ``a = rate``.

    Both fits have closed forms: :math:`\hat\lambda = N/\sum_m T_m` from
    event times, and events over total inspected time from interval counts.
    """

    parameter_names = ("rate",)

    def __init__(self,rate=None):
        self.parameters = None if rate is None else [rate]

    @property
    def rate(self):
        return None if self.parameters is None else float(self.parameters[0])

    @rate.setter
    def rate(self,value):
        self.parameters = None if value is None else [value]

    def intensity(self,t):
        return self.parameters[0]*np.ones_like(np.asarray(t,dtype=float))

    def cumulative_intensity(self,t1,t0=0):
        return self.parameters[0]*(np.asarray(t1,dtype=float) - np.asarray(t0,dtype=float))

    def log_intensity(self,t):
        return np.log(self.parameters[0])*np.ones_like(np.asarray(t,dtype=float))

    def random_arrival_times(self,T,t0=0,size=1,random_state=None):
        """Event times in ``(t0, T]`` for ``size`` assets.

        ``T`` is one end of observation for every asset or a list of them, as
        in :meth:`PowerLawNHPP.random_arrival_times`. Interarrival times are
        exponential with mean ``1/rate``.
        """
        if isinstance(T,(int,float)):
            T = [T]*size
        elif not isinstance(T,list):
            raise TypeError(
                "T must be a number (one suspension time for every asset) or a "
                f"list of them, got {type(T).__name__}"
            )
        elif len(T) != size:
            raise ValueError(
                f"got {len(T)} suspension times for size={size}; pass one per "
                "asset, or a single number for all of them"
            )

        rng = np.random.default_rng(random_state)
        rate = self.parameters[0]
        t = []
        for m in range(size):
            # The count in the window is Poisson; given the count, the times
            # are iid uniform on it. Equivalent to exponential gaps, but one
            # draw per asset rather than a loop over events.
            n = rng.poisson(rate*(T[m] - t0))
            t.append(np.sort(rng.uniform(t0,T[m],n)).tolist())
        return t

    def nnlf_gradient(self,p,event_times,truncation_times=None):
        r"""Analytic gradient of :meth:`nnlf`.

        :math:`\ell = N\log\lambda - \lambda\sum_m T_m`, the sum running
        over the assets that have a truncation time, as in :meth:`nnlf`. So
        :math:`\partial\ell/\partial\lambda = N/\lambda - \sum_m T_m`.
        Returns minus that.
        """
        rate = p[0]
        if isinstance(event_times,np.ndarray):
            event_times = event_times.tolist()
        n_events = sum(len(events) for events in event_times)
        exposure = 0.0
        if truncation_times is not None:
            exposure = sum(T for T in truncation_times if T is not None)
        return -np.array([n_events/rate - exposure])

    @staticmethod
    def _rate_estimate(n_events,exposure,what):
        if n_events == 0:
            raise ValueError(
                f"cannot fit: no events observed across any {what}, so the "
                "maximum-likelihood rate is 0, on the boundary of the "
                "parameter space"
            )
        if not exposure > 0:
            raise ValueError(f"cannot fit: the total observation time is {exposure}")
        return np.array([n_events/exposure])

    def fit(self,event_times,truncation_times=None,*,alpha=0.05,
            ndt_kwds=None,ci_method="transformed"):
        r"""Fit by maximum likelihood, :math:`\hat\lambda = N/\sum_m T_m`.

        Parameters are as for :meth:`PowerLawNHPP.fit`: if
        ``truncation_times`` is omitted, each asset's last event is its
        truncation time. Only the Hessian is numerical, for the standard
        error; for this model it equals :math:`\hat\lambda/\sqrt N` on the
        natural scale.
        """
        event_times = self._validate_event_times(event_times)
        tau = self._resolve_truncation_times(event_times, truncation_times)
        n_events = sum(len(e) for e in event_times)
        exposure = float(np.sum(tau))
        p_hat = self._rate_estimate(n_events, exposure, "asset")

        # The likelihood is written out rather than taken from nnlf: when
        # truncation_times is omitted the window ends at the last event, which
        # nnlf rejects as a truncation time, and passing None instead would
        # drop the compensator and give the Hessian of a different function.
        def objective(p):
            rate = p[0]
            return -(n_events*np.log(rate) - rate*exposure) if rate > 0 else np.inf

        return result_at(
            objective,
            p_hat,
            transform=self.parameter_transform,
            alpha=alpha,
            names=self.parameter_names,
            ndt_kwds=ndt_kwds,
            ci_method=ci_method,
        )

    def fit_interval(self,ni,ins,p0=None,cumulative=False,*,alpha=0.05,
                     ndt_kwds=None,optimizer_kwds=None,ci_method="transformed"):
        """Fit from interval counts: total events over total inspected time.

        Arguments are as for :meth:`PoissonProcess.fit_interval`. ``p0`` and
        ``optimizer_kwds`` are accepted for compatibility and ignored, since
        no optimiser runs.
        """
        _check_list_of_lists(ni,"number of events")
        _check_list_of_lists(ins,"inspections")
        n_events, exposure = 0.0, 0.0
        for m in range(len(ni)):
            counts = np.diff(ni[m]) if cumulative else np.asarray(ni[m],dtype=float)
            if len(counts) > 0:
                n_events += float(np.sum(counts))
                exposure += float(ins[m][-1] - ins[m][0])
        p_hat = self._rate_estimate(n_events, exposure, "interval")

        return result_at(
            lambda p: self.nnlf_interval(p,ni,ins,cumulative=cumulative),
            p_hat,
            transform=self.parameter_transform,
            alpha=alpha,
            names=self.parameter_names,
            ndt_kwds=ndt_kwds,
            ci_method=ci_method,
        )

    def mcf_confidence_interval(self,t,p_cov,*,alpha=0.05):
        r"""Pointwise interval on the mean cumulative function :math:`\lambda t`.

        Delta method on :math:`\log M(t) = \log\lambda + \log t`, as for
        the ``"mcf"`` kind of :meth:`PowerLawNHPP.mcf_confidence_interval`:
        :math:`M(t)\exp(\pm z\,\mathrm{se}(\hat\lambda)/\hat\lambda)`.
        The relative width is the same at every ``t``. ``p_cov`` is the
        (1, 1) covariance of the rate, e.g. ``FitResult.cov``.
        """
        t = np.asarray(t,dtype=float)
        if np.any(t < 0):
            raise ValueError("times must be non-negative")
        rate = self.parameters[0]
        w = stats.norm.ppf(1.0 - alpha/2.0)*np.sqrt(np.asarray(p_cov,dtype=float).item())/rate
        M = self.cumulative_intensity(t)
        return M*np.exp(-w), M*np.exp(w)


class PowerLawNHPP(PoissonProcess):

    parameter_names = ("a", "b")

    def __init__(self,a,b):
        self.parameters = [a,b]
    
    def intensity(self,t):
        a,b = self.parameters
        return a*b*t**(b-1)
    
    def random_arrival_times(self,T,t0=0,size=1):

        if isinstance(T,int):
            T = [T]*size
        elif not isinstance(T,list):
            raise TypeError(
                "T must be an int (one suspension time for every asset) or a "
                f"list of them, got {type(T).__name__}"
            )
        elif len(T) != size:
            raise ValueError(
                f"got {len(T)} suspension times for size={size}; pass one per "
                "asset, or a single int for all of them"
            )

        t = [ [] for m in range(size)]
        a,b = [*self.parameters]
        for m in range(size):
            t_next = t0*1.0
            while t_next < T[m]:
                t_last = t_next*1.0
                t[m].append(t_last)
                U = np.random.rand()
                t_next = (-np.log(1-U)/a + t_last**b)**(1/b)
        
        t = [t[m][1::] for m in range(size)]
        return t

    def cumulative_intensity(self, t1, t0=0):
        a,b = [*self.parameters]
        return a*(t1**b-t0**b)
    
    def log_intensity(self, t):
        a,b = [*self.parameters]
        return np.log(a)+np.log(b)+(b-1)*np.log(t)

    def nnlf_gradient(self,p,event_times,truncation_times=None):
        r"""Analytic score of the power-law NHPP negative log-likelihood.

        With intensity :math:`\lambda(t)=a b t^{b-1}` and cumulative intensity
        :math:`\Lambda(T)=a T^{b}`, the log-likelihood across assets is

        .. math::
            \ell = N\log a + N\log b + (b-1)S - a\sum_m T_m^{b}

        where :math:`N` is the total number of events and
        :math:`S=\sum_m\sum_k \log t_{mk}`. The compensator sum runs only over
        assets that actually have a truncation time, matching :meth:`nnlf`,
        which omits the :math:`-\Lambda(T)` term when the truncation time is
        ``None``. Keeping the two consistent matters: an objective and a
        gradient that disagree will send the optimiser somewhere neither of
        them minimises.

        .. math::
            \partial\ell/\partial a &= N/a - \sum_m T_m^{b} \\
            \partial\ell/\partial b &= N/b + S - a\sum_m T_m^{b}\log T_m

        Setting these to zero recovers :math:`\hat a = N/\sum_m T_m^{b}` and
        the profile equation for :math:`b`.

        Returns the gradient of the *negative* log-likelihood -- that is,
        minus the score -- ordered ``(a, b)`` to match :meth:`nnlf`.
        """
        a, b = p[0], p[1]

        if isinstance(event_times,np.ndarray):
            event_times = event_times.tolist()

        n_events = 0
        sum_log_t = 0.0
        for events in event_times:
            n_events += len(events)
            for t in events:
                sum_log_t += np.log(t)

        sum_Tb = 0.0
        sum_Tb_logT = 0.0
        if truncation_times is not None:
            for m,_ in enumerate(event_times):
                T = truncation_times[m]
                if T is None:
                    continue
                Tb = T**b
                sum_Tb += Tb
                sum_Tb_logT += Tb*np.log(T)

        dl_da = n_events/a - sum_Tb
        dl_db = n_events/b + sum_log_t - a*sum_Tb_logT

        return -np.array([dl_da, dl_db])
    
    def fit(self,event_times,truncation_times=None,*,alpha=0.05,
            ndt_kwds=None,ci_method="transformed"):
        """Fit by maximum likelihood using the closed-form estimate.

        The MLE reduces to a single equation in the shape parameter, so no
        general-purpose optimiser runs; see :meth:`_profile_mle`. Only the
        Hessian is computed numerically, to obtain standard errors.

        Parameters
        ----------
        event_times : list of lists, or 2D ndarray
            ``event_times[asset][k]`` is the k-th event time for that asset.
        truncation_times : list, optional
            End of observation per asset. If omitted, each asset's last event
            is treated as its truncation time.
        alpha : float
            Significance level; 0.05 gives 95% intervals.

        Returns
        -------
        FitResult
        """
        event_times = self._validate_event_times(event_times)
        tau = self._resolve_truncation_times(event_times, truncation_times)
        p_hat = self._profile_mle(event_times, tau)

        return result_at(
            lambda p: self.nnlf(p,event_times,truncation_times=truncation_times),
            p_hat,
            transform=self.parameter_transform,
            alpha=alpha,
            names=self.parameter_names,
            ndt_kwds=ndt_kwds,
            ci_method=ci_method,
        )

    #: Upper limit of the shape-parameter bracket search. A root beyond this
    #: means the data cannot identify a shape at all, not that b is large.
    _MAX_SHAPE = 1e4

    @staticmethod
    def _profile_score(b, n_events, sum_log_t, tau):
        r"""Score for :math:`b` after eliminating :math:`a`.

        Substituting :math:`\hat a(b) = N/\sum_m T_m^b` into the likelihood
        leaves a single equation in :math:`b`:

        .. math::
            N/b + S - N\frac{\sum_m T_m^b \log T_m}{\sum_m T_m^b} = 0

        The ratio is evaluated with weights :math:`(T_m/T_{max})^b \le 1`
        rather than :math:`T_m^b` directly. Written the obvious way it
        overflows for even moderate ``b`` (400**200 is inf), which turns the
        bracket search into a hunt through nan.
        """
        log_tau = np.log(tau)
        w = np.exp(b * (log_tau - log_tau.max()))
        return n_events/b + sum_log_t - n_events*np.sum(w*log_tau)/np.sum(w)

    @classmethod
    def _profile_mle(cls, event_times, tau):
        r"""Maximum-likelihood estimate of ``(a, b)``.

        Solves the profile score above for :math:`b` by bracketed root
        finding, then recovers :math:`\hat a = N/\sum_m T_m^{\hat b}`.

        When every :math:`T_m` is equal the ratio collapses to :math:`\log T`
        and the root is exactly the Crow closed form
        :math:`N/\sum_m\sum_k\log(T_m/t_{mk})`; this generalises that estimator
        rather than replacing it.

        A bracket always exists for identifiable data: the score tends to
        :math:`+\infty` as :math:`b\to0^+`, and to
        :math:`-\sum_m\sum_k\log(T_{max}/t_{mk}) < 0` as :math:`b\to\infty`.
        """
        tau = np.asarray(tau, dtype=float)
        n_events = sum(len(e) for e in event_times)
        if n_events == 0:
            raise ValueError(
                "cannot fit: no events observed across any asset"
            )
        sum_log_t = sum(np.log(t) for events in event_times for t in events)

        def score(b):
            return cls._profile_score(b, n_events, sum_log_t, tau)

        lo, hi = 1e-8, 1.0
        while score(hi) > 0:
            hi *= 2.0
            if hi > cls._MAX_SHAPE:
                raise ValueError(
                    "the likelihood has no interior maximum in the shape "
                    "parameter: every event coincides with its asset's "
                    "truncation time, so the data cannot identify a shape"
                )

        b_hat = opt.brentq(score, lo, hi)
        a_hat = n_events / np.sum(tau ** b_hat)
        return np.array([a_hat, b_hat])
    
    def mcf_confidence_interval(self,t,p_cov,kind="mcf",*,alpha=0.05,
                                ndt_kwds=None):
    
        if kind.lower() not in ["time", "mcf"]:
            raise ValueError(f"kind must be 'time' or 'mcf', got {kind!r}")
        if not all((t[ii+1]-t[ii]) >= 0 for ii in range(len(t)-1)):
            raise ValueError("time vector must be sorted")
        if t[0] < 0:
            raise ValueError("times must be non-negative")
        ndt_kwds = {} if ndt_kwds is None else dict(ndt_kwds)
        c = stats.norm.ppf(1.0 - alpha/2.0)
        if t[0] == 0:
            print('Warning: inserting nan for t==0 since logM(t) is undefined.')
            prependNaN = True
            t = t[1::]
        else:
            prependNaN = False

        #Confidence intervals using the Delta Method on the log(M(t)) and then 
        # transforming back. 
        #  The below is a bit lazy and uses numerical gradients. Might use analytical gradients later.
        a,b = self.parameters
        p = np.array([a,b])
        M = self.cumulative_intensity(t)
        if kind.lower() == "time":
            u = np.log(t)
            fun = lambda x: 1/x[1] * (np.log(M)-np.log(x[0]))
            g = ndt.Gradient(fun,**ndt_kwds)(p)
            w = c*np.sqrt( np.sum(g@p_cov*g,axis=1) )
            ML,MU = self.cumulative_intensity(np.exp(u+w)),self.cumulative_intensity(np.exp(u-w))

        elif kind.lower() == "mcf":
            u = np.log(M)
            fun = lambda x: x[1]*np.log(t)+np.log(x[0])
            g = ndt.Gradient(fun,**ndt_kwds)(p)
            w = c*np.sqrt( np.sum(g@p_cov*g,axis=1) )
            ML,MU = np.exp(u-w),np.exp(u+w)
        
        if prependNaN:
            ML = np.insert(ML,0,np.nan)
            MU = np.insert(MU,0,np.nan)
        
        return ML,MU


class _MinimalRepairProcess(PoissonProcess):
    """NHPP built from a lifetime distribution. Use
    ``PoissonProcess.from_distribution``; it has no free parameters to fit."""

    def __init__(self,dist):
        self.dist = dist
        self.parameters = ()

    def intensity(self,t):
        return self.dist.hazard(t)

    def cumulative_intensity(self,t1,t0=0):
        t1 = np.asarray(t1,dtype=float)
        t0 = np.asarray(t0,dtype=float)
        return self.dist.log_reliability(t0) - self.dist.log_reliability(t1)

    def fit(self,*args,**kwargs):
        raise NotImplementedError(
            "a process built from a distribution has no parameters of its own; "
            "fit the distribution instead"
        )

    def fit_interval(self,*args,**kwargs):
        return self.fit()
