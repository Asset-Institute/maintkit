# note that all packages must have licenses that permit commercial use!
from scipy import stats as stats
from scipy import optimize as opt
from scipy import special as special
from scipy.integrate import quad
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numdifftools as ndt
from maintkit.inference import fit_mle, result_from_covariance
from maintkit.transforms import Composite, Identity, Log

class ReliabilityDistribution(stats.rv_continuous):

    #: Transform used when fitting. Subclasses override for constrained
    #: parameters (see Weibull, which uses Log for positive eta/beta).
    parameter_transform = Identity()

    #: Parameter names, used only for FitResult.summary().
    parameter_names = None

    def __init__(self,*args,**kwargs): #need *args and **kwargs so that I pass these into the methods inherited from the parent class!
        stats.rv_continuous.__init__(self,*args,**kwargs)
        self.a = 0

    def reliability(self,x,*args,**kwargs):
        return self.sf(x,*args,**kwargs)
    
    def log_reliability(self,x,*args,**kwargs):
        return self.logsf(x,*args,**kwargs)
    
    def hazard(self,x,*args,**kwargs):
        return np.exp(self.logpdf(x,*args,**kwargs)-self.log_reliability(x,*args,**kwargs))
   
    def conditional_reliability(self,tau,t0):
        return np.exp(self.log_reliability(t0+tau) - self.log_reliability(t0))
    
    def fit(self,ti,p0,observed="all",*,alpha=0.05,ndt_kwds=None,
            optimizer_kwds=None,ci_method="transformed",
            use_analytic_gradient=True):
        """Fit by maximum likelihood, handling right-censored observations.

        Overrides ``scipy.stats`` fitting, which does not handle censoring.

        Parameters
        ----------
        ti : array_like
            Observed times.
        p0 : array_like
            Starting values, in natural parameters.
        observed : array_like or "all"
            1 for an observed failure, 0 for a right-censored observation.
        alpha : float
            Significance level; 0.05 gives 95% intervals.
        ci_method : {'transformed', 'natural'}
            'transformed' (default) builds intervals in the unconstrained
            space and maps them back, so bounds respect parameter constraints.
            'natural' reproduces the symmetric intervals returned by versions
            before the fitters were consolidated.
        use_analytic_gradient : bool
            Use the subclass's ``nnlf_gradient`` when it defines one (Weibull
            does). Set False to fall back to finite differences, e.g. to
            compare against results produced before the score was available.

        Returns
        -------
        FitResult
        """
        # Use the closed-form score when the subclass provides one. Removes the
        # finite-difference noise that otherwise stops BFGS short of its gtol.
        score = getattr(self, "nnlf_gradient", None) if use_analytic_gradient else None
        gradient = (lambda p: score(p,ti,observed)) if score is not None else None

        return fit_mle(
            lambda p: self.nnlf(p,ti,observed),
            p0,
            gradient=gradient,
            transform=self.parameter_transform,
            alpha=alpha,
            names=self.parameter_names,
            optimizer_kwds=optimizer_kwds,
            ndt_kwds=ndt_kwds,
            ci_method=ci_method,
        )

    def fit_interval(self,ti,ins,p0,observed="all",bnds=None,*,alpha=0.05,
                     ndt_kwds=None,optimizer_kwds=None,ci_method="transformed"):
        """Fit by maximum likelihood from interval-censored observations.

        ``ins`` holds the lower bound of each interval and ``ti`` the upper
        bound. See :meth:`fit` for the remaining parameters.

        Returns
        -------
        FitResult
        """
        return fit_mle(
            lambda p: self.nnlf_interval(p,ti,ins,observed),
            p0,
            transform=self.parameter_transform,
            alpha=alpha,
            names=self.parameter_names,
            optimizer_kwds=optimizer_kwds,
            ndt_kwds=ndt_kwds,
            ci_method=ci_method,
        )


    def truncated_mean(self,T,*args,**kwds):
        r"""Mean of the lifetime given failure by ``T``, :math:`\mathbb{E}[X \mid X \le T]`.

        .. math::
            \bar M(T) = \frac{1}{F(T)}\int_{a}^{T} x\,f(x)\,dx,

        where :math:`a` is the lower end of the support. Computed by numerical
        integration; subclasses with a closed form (``Weibull``) override it.
        Returns ``nan`` where :math:`F(T) = 0`.
        """
        T = np.asarray(T,dtype=float)
        lower = self.support(*args,**kwds)[0]
        out = np.full(T.shape,np.nan)
        for idx,t in np.ndenumerate(T):
            F = float(self.cdf(t,*args,**kwds))
            if F > 0:
                num = quad(lambda x: x*self.pdf(x,*args,**kwds),lower,t)[0]
                out[idx] = num/F
        return out.item() if out.ndim == 0 else out

    def freeze(self, *args, **kwds):
        # Define freeze so that scipy's definition of __call__ yields a frozen distribution 
        # with the reliability-specific methods defined here. The frozen distribution is not 
        # a subclass of anything in scipy.
        return ReliabilityDistributionFrozen(self, *args, **kwds)
    

class ReliabilityDistributionFrozen:
    """A distribution with its parameters fixed, by composition.

    Holds the unfrozen distribution and the bound parameters, and forwards the
    standard distribution calls to it with those parameters applied. The
    reliability-specific methods -- ``reliability``, ``hazard`` and the rest --
    are defined here on top.

    It is not a subclass of anything in ``scipy``.
    """

    #: Standard distribution methods forwarded to the unfrozen distribution.
    #: Each takes the fixed parameters as trailing arguments, exactly as the
    #: unfrozen call would: ``frozen.cdf(x)`` is ``dist.cdf(x, *args, **kwds)``.
    _DELEGATED = frozenset({
        "pdf", "logpdf", "cdf", "logcdf", "sf", "logsf", "ppf", "isf",
        "rvs", "mean", "var", "std", "median", "moment", "entropy",
        "interval", "support", "stats", "expect",
    })

    def __init__(self, dist, *args, **kwds):
        self.dist = dist
        self.args = args
        self.kwds = kwds

    def __getattr__(self, name):
        # Only reached for names not found normally, so the methods defined on
        # the class take precedence. Names starting with "_" are rejected up
        # front so a missing dunder (pickling, copy) does not recurse through
        # self.dist before __init__ has run.
        if name.startswith("_") or name not in self._DELEGATED:
            raise AttributeError(
                f"{type(self).__name__!r} object has no attribute {name!r}"
            )
        method = getattr(self.dist, name)
        return lambda *a, **k: method(*a, *self.args, **{**self.kwds, **k})

    def reliability(self,x):
        return self.dist.sf(x,*self.args, **self.kwds)
    def log_reliability(self,x):
        return self.dist.logsf(x,*self.args, **self.kwds)
    def hazard(self,x):
        return self.dist.hazard(x,*self.args, **self.kwds)
    def conditional_reliability(self,tau,t0):
        return np.exp(self.dist.log_reliability(t0+tau,*self.args, **self.kwds) - self.dist.log_reliability(t0,*self.args, **self.kwds))

    def truncated_mean(self,T):
        return self.dist.truncated_mean(T,*self.args,**self.kwds)

    def plot(self,type:str='pdf',figkwds=None,pltkwds=None,ax=None,t0=None):
        """
        Plot one characteristic of the frozen distribution.

        Parameters
        ----------
        type : {'pdf','cdf','reliability','hazard','conditional_reliability'}
            Which curve to plot.
        figkwds : dict, optional
            Passed to ``matplotlib.pyplot.subplots``; used only when ``ax is None``.
        pltkwds : dict, optional
            Passed to ``matplotlib.axes.Axes.plot``.
        ax : matplotlib.axes.Axes, optional
            Axes to draw on. Created if not supplied.
        t0 : float, optional
            Required when ``type='conditional_reliability'``.

        Returns
        -------
        matplotlib.axes.Axes
        """
        valid = ['pdf','cdf','reliability','hazard','conditional_reliability']
        if type not in valid:
            raise ValueError(f"type must be one of {valid}, got {type!r}")
        if type == 'conditional_reliability' and t0 is None:
            raise ValueError("t0 must be specified for conditional_reliability")

        # avoid mutable default arguments
        figkwds = {} if figkwds is None else figkwds
        pltkwds = {} if pltkwds is None else pltkwds

        # Bound methods are looked up lazily, by name, so asking for one curve
        # does not require every other one to exist. Storing self.pdf directly
        # here would evaluate all five on every call.
        curves = {
            'pdf':         ('pdf',         "f(t)"),
            'cdf':         ('cdf',         "F(t)"),
            'reliability': ('reliability', "R(t)"),
            'hazard':      ('hazard',      r"$\lambda(t)$"),
            'conditional_reliability': (
                'conditional_reliability', f"R(t+{t0}|{t0})",
            ),
        }
        name,ylabel = curves[type]
        method = getattr(self, name)
        fun = ((lambda x: method(x, t0)) if type == 'conditional_reliability'
               else method)

        t = np.linspace(self.ppf(0.001),self.ppf(0.999),1000)
        if ax is None:
            _,ax = plt.subplots(**figkwds)

        ax.plot(t,fun(t),**pltkwds)
        ax.set_xlabel("t")
        ax.set_ylabel(ylabel)

        return ax

class ReliabilityFromHazard(ReliabilityDistribution):
    r"""Lifetime distribution built from an arbitrary hazard function.

    Given :math:`h(t)`, the cumulative hazard is
    :math:`H(t)=\int_0^t h(u)\,du` and everything else follows from it:

    .. math::
        R(t) = e^{-H(t)}, \qquad F(t) = 1 - e^{-H(t)}, \qquad
        f(t) = h(t)\,e^{-H(t)}.

    ``h`` must accept a scalar, since the integration calls it one point at a
    time. A function written for arrays usually works anyway -- ``np.ones_like``
    and friends accept scalars -- but a hazard that indexes its argument will
    not.
    """

    def __init__(self,h,*args,**kwargs):
        self.hazard = h
        ReliabilityDistribution.__init__(self,*args,**kwargs)

    def _integrate_hazard(self,t):
        r"""``H(t)`` at each point of ``t``, which need not be sorted.

        Integrates from 0 to the smallest point, then between consecutive
        points, and accumulates. 
        """
        t = np.atleast_1d(np.asarray(t,dtype=float))

        order = np.argsort(t)
        ordered = t[order]

        # Below the support there is no accumulated hazard at all.
        positive = ordered > 0
        edges = np.concatenate([[0.0], ordered[positive]])
        segments = np.array([
            quad(self.hazard, lo, hi)[0]
            for lo, hi in zip(edges[:-1], edges[1:])
        ])

        H_ordered = np.zeros(ordered.size)
        H_ordered[positive] = np.cumsum(segments)

        H = np.empty_like(H_ordered)
        H[order] = H_ordered        # undo the sort
        return H

    def _cdf(self,t):
        return -np.expm1(-self._integrate_hazard(t))

    def _sf(self,t):
        # Directly, rather than 1 - cdf, which loses every digit in the tail.
        return np.exp(-self._integrate_hazard(t))

    def _logsf(self,t):
        return -self._integrate_hazard(t)

    def _pdf(self,t):
        h = np.array([float(self.hazard(v)) for v in np.atleast_1d(t)])
        return h*np.exp(-self._integrate_hazard(t))

    def _logpdf(self,t):
        h = np.array([float(self.hazard(v)) for v in np.atleast_1d(t)])
        with np.errstate(divide="ignore"):
            return np.log(h) - self._integrate_hazard(t)

class Exponential(ReliabilityDistribution):
    r"""Exponential distribution, parameterised by the mean.

    The single parameter is the **mean** :math:`\theta = \mathbb{E}[T]`, which
    is also the reciprocal of the failure rate, :math:`\theta = 1/\lambda`.

    This is deliberately the same quantity that ``scipy.stats`` calls
    ``scale``, so there is no conversion anywhere in the class: ``fit``,
    ``nnlf``, ``nnlf_gradient`` and the inherited distribution methods all
    speak the same parameter. A fitted value drops straight into a frozen
    distribution::

        res  = Exponential().fit(ti, observed=observed)
        dist = Exponential()(scale=res.params[0])
        dist.reliability(t)

    It is also consistent with :class:`Weibull`, whose ``eta`` is likewise a
    scale.
    """

    parameter_transform = Log()
    parameter_names = ("mean",)

    def _pdf(self,t):
        return np.exp(-t)

    def _cdf(self,t):
        return 1-np.exp(-t)

    @staticmethod
    def _scalar(p):
        """Accept a scalar or a length-1 array, as fit_mle passes an array."""
        return float(np.atleast_1d(np.asarray(p, dtype=float))[0])

    @staticmethod
    def _failure_count(ti, observed):
        if isinstance(observed,str) and observed == "all":
            return float(len(ti))
        return float(np.sum(observed))

    def nnlf(self,p,ti,observed="all"):
        r"""Negative log-likelihood as a function of the mean.

        .. math::
            \ell(\theta) = -r\log\theta - \frac{1}{\theta}\sum_i t_i

        The sum runs over all observations, censored included, since
        :math:`\log f` and :math:`\log S` share the :math:`-t/\theta` term.
        """
        mean = self._scalar(p)
        ti = np.asarray(ti, dtype=float)

        if isinstance(observed,str) and observed == "all":
            observed = np.ones(ti.shape)
        observed = np.asarray(observed, dtype=float)

        loglike = sum(self.logpdf(ti[observed==1],0,mean)) + \
            sum(self.logsf(ti[observed==0],0,mean)) # deals with right censoring

        return -loglike

    def nnlf_gradient(self,p,ti,observed="all"):
        r"""Analytic score, with respect to the mean.

        .. math::
            \partial\ell/\partial\theta
              = \frac{1}{\theta^{2}}\left(\sum_i t_i - r\theta\right)

        Returned negated, to match :meth:`nnlf`.
        """
        mean = self._scalar(p)
        ti = np.asarray(ti, dtype=float)
        r = self._failure_count(ti, observed)
        return -np.array([(np.sum(ti) - r*mean) / mean**2])

    def fit(self,ti,observed="all",*,alpha=0.05,ci_method="transformed"):
        r"""Closed-form maximum-likelihood fit of the mean.

        Both the estimate and its information are analytic,

        .. math::
            \hat\theta = \frac{\sum_i t_i}{r},
            \qquad
            I(\hat\theta) = \frac{r}{\hat\theta^{2}},
            \qquad
            \operatorname{se}(\hat\theta) = \frac{\hat\theta}{\sqrt r},

        so no optimiser runs and no Hessian is differenced.

        Returns
        -------
        FitResult
            ``params[0]`` is the mean, usable directly as ``scale=``.
        """
        ti = np.asarray(ti, dtype=float)
        r = self._failure_count(ti, observed)
        if r <= 0:
            raise ValueError("cannot fit: no observed failures")

        mean_hat = np.sum(ti)/r
        cov = np.array([[mean_hat**2 / r]])

        return result_from_covariance(
            [mean_hat], cov,
            transform=self.parameter_transform,
            alpha=alpha,
            names=self.parameter_names,
            nnlf_value=self.nnlf(mean_hat, ti, observed),
            ci_method=ci_method,
        )

class Weibull(ReliabilityDistribution):

    # eta (scale) and beta (shape) are both strictly positive, so fit on the
    # log scale.
    parameter_transform = Log()
    parameter_names = ("eta", "beta")

    def _pdf(self,t,beta):
        return stats.distributions.weibull_min.pdf(t,beta)
   
    def _cdf(self,t,beta):
        return stats.distributions.weibull_min.cdf(t,beta)
    
    def _sf(self,t,beta):
        return stats.distributions.weibull_min.sf(t,beta)
   
    def _logsf(self,t,beta):
        return stats.distributions.weibull_min.logsf(t,beta)
   
    def _logpdf(self,t,beta):
        return stats.distributions.weibull_min.logpdf(t,beta)

    def truncated_mean(self,T,beta,loc=0,scale=1):
        r"""Closed form of :math:`\mathbb{E}[X \mid X \le T]`.

        With :math:`\eta` the scale and :math:`P(a,x)` the regularised lower
        incomplete gamma function,

        .. math::
            \bar M(T) = \frac{\eta\,\Gamma(1+1/\beta)\,
                         P\!\left(1+1/\beta,\,(T/\eta)^\beta\right)}{F(T)}.

        Returns ``nan`` where :math:`F(T) = 0`.
        """
        T = np.asarray(T,dtype=float)
        z = np.clip((T-loc)/scale,0,None)**beta
        F = -np.expm1(-z)
        k = 1 + 1/beta
        with np.errstate(divide="ignore",invalid="ignore"):
            out = np.where(F > 0,
                           loc + scale*special.gamma(k)*special.gammainc(k,z)/F,
                           np.nan)
        return out.item() if out.ndim == 0 else out
   
    def nnlf(self,p,ti,observed="all"):
        loc = 0
        eta = p[0]
        beta = p[1]

        # handle case where all are observed
        if isinstance(observed,str) and observed == "all":
            observed = np.ones(ti.shape)
        
        loglike = sum(self.logpdf(ti[observed==1],beta,loc,eta)) + \
            sum(self.log_reliability(ti[observed==0],beta,loc,eta)) # deals with right censoring
        
        return -loglike
    
    def nnlf_interval(self,p,ti,ins,observed="all"):
        loc = 0
        eta = p[0]
        beta = p[1]

        # handle case where all are observed
        if isinstance(observed,str) and observed == "all":
            observed = np.ones(ti.shape)
        
        idxo, = np.where(observed==1)
        loglike = sum( np.log(self.cdf(ti[idxo],beta,loc,eta)-self.cdf(ins[idxo],beta,loc,eta)) ) +\
            sum(self.log_reliability(ti[observed==0],beta,loc,eta)) # deals with right censoring
        
        return -loglike
    
    def nnlf_gradient(self,p,ti,observed="all"):
        r"""Analytic score of the right-censored Weibull negative log-likelihood.

        With :math:`u_i = \log(t_i/\eta)`, :math:`z_i = (t_i/\eta)^\beta`,
        :math:`\delta_i` the failure indicator and :math:`r = \sum \delta_i`,
        the log-likelihood is

        .. math::
            \ell = r\log\beta - r\log\eta
                   + (\beta-1)\sum \delta_i u_i - \sum z_i

        (the :math:`-\sum z_i` runs over all observations, since
        :math:`\log f` contains :math:`-z` and :math:`\log S = -z`), giving

        .. math::
            \partial\ell/\partial\eta  &= (\beta/\eta)\left(\sum z_i - r\right) \\
            \partial\ell/\partial\beta &= r/\beta + \sum \delta_i u_i
                                          - \sum z_i u_i

        Setting these to zero recovers the textbook censored-Weibull equations
        :math:`\eta^\beta = \sum t_i^\beta / r` and
        :math:`1/\beta = \sum t_i^\beta \log t_i / \sum t_i^\beta
        - r^{-1}\sum \delta_i \log t_i`.

        Returns the gradient of the *negative* log-likelihood, ordered
        ``(eta, beta)`` to match :meth:`nnlf`.
        """
        eta, beta = p[0], p[1]
        ti = np.asarray(ti, dtype=float)

        if isinstance(observed,str) and observed == "all":
            observed = np.ones(ti.shape)
        observed = np.asarray(observed, dtype=float)

        u = np.log(ti) - np.log(eta)
        z = np.exp(beta*u)
        r = observed.sum()

        dl_deta  = (beta/eta)*(z.sum() - r)
        dl_dbeta = r/beta + np.sum(observed*u) - np.sum(z*u)

        return -np.array([dl_deta, dl_dbeta])   # nnlf = -loglikelihood


    def anderson_darling_test(self,ti,observed="all"):
        """
            Uses transformation noted here: https://en.wikipedia.org/wiki/Anderson%E2%80%93Darling_test (see Tests for other distributions). 
            This currently only works for samples without censored data.
        """
        if observed != "all":
            ValueError("This function does not yet work for censored samples, so observed must be ""all"" ")
        else:
            x = np.log(1.0/ti)
            return stats.anderson(x,dist='gumbel_r')

class Gamma(ReliabilityDistribution):
    
    # eta (scale) and beta (shape) are both strictly positive, so fit on the
    # log scale.
    parameter_transform = Log()
    parameter_names = ("eta", "beta")

    def _pdf(self,x,beta,eta):
        return stats.distributions.gamma.pdf(x, beta, scale=eta)
   
    def _cdf(self,x,beta,eta):
        return stats.distributions.gamma.cdf(x, beta, scale=eta)
    
    def _sf(self,x,beta,eta):
        return stats.distributions.gamma.sf(x, beta, scale=eta)
   
    def _logsf(self,x,beta,eta):
        return stats.distributions.gamma.logsf(x, beta, scale=eta)
   
    def _logpdf(self,x,beta,eta):
        return stats.distributions.gamma.logpdf(x, beta, scale=eta)
   
    def nnlf(self,p,xi,observed="all"):
        # loc = 0
        eta = p[0]
        beta = p[1]

        # handle case where all are observed
        if isinstance(observed,str) and observed == "all":
            observed = np.ones(xi.shape)
        
        loglike = sum(self.logpdf(xi[observed==1], beta, eta)) + \
            sum(self.log_reliability(xi[observed==0], beta, eta)) # deals with right censoring
        
        return -loglike

    def nnlf_gradient(self,p,xi,observed="all"):
        r"""Analytic score of the right-censored negative log-likelihood.

        For an observed failure, :math:`\partial\ell/\partial\eta =
        t/\eta^{2} - \beta/\eta` and :math:`\partial\ell/\partial\beta =
        \log t - \log\eta - \psi(\beta)`. For a censored one the scale
        derivative is :math:`(t/\eta)\,h(t)`, but the shape derivative
        involves the incomplete gamma differentiated with respect to its
        parameter, which has no elementary form and is taken by central
        difference on ``logsf``.

        Without this ``fit`` falls back to finite differences and BFGS stops
        on precision loss. Returns the gradient of the *negative*
        log-likelihood, ordered ``(eta, beta)`` to match :meth:`nnlf`.
        """
        eta, beta = float(p[0]), float(p[1])
        xi = np.asarray(xi,dtype=float)

        if isinstance(observed,str) and observed == "all":
            observed = np.ones(xi.shape)
        observed = np.asarray(observed,dtype=float)
        failed, censored = xi[observed==1], xi[observed==0]

        dl_deta = np.sum(failed)/eta**2 - failed.size*beta/eta
        dl_dbeta = (np.sum(np.log(failed)) - failed.size*np.log(eta)
                    - failed.size*special.digamma(beta))

        if censored.size:
            hazard = np.exp(self.logpdf(censored,beta,eta)
                            - self.log_reliability(censored,beta,eta))
            dl_deta += np.sum(censored/eta*hazard)
            h = 1e-6*max(1.0,beta)
            dl_dbeta += np.sum(
                (self.log_reliability(censored,beta+h,eta)
                 - self.log_reliability(censored,beta-h,eta))/(2*h)
            )

        return -np.array([dl_deta, dl_dbeta])   # nnlf = -loglikelihood

    def nnlf_interval(self,p,ui,li,observed="all"):  #ui, li: upper, lower bounds
        # loc = 0
        eta = p[0]
        beta = p[1]

        # handle case where all are observed
        if isinstance(observed,str) and observed == "all":
            observed = np.ones(ui.shape)
        
        idxo, = np.where(observed==1)
        loglike = sum( np.log(self.cdf(ui[idxo],beta,eta)-self.cdf(li[idxo],beta,eta)) ) +\
            sum(self.log_reliability(ui[observed==0],beta,eta)) # deals with right censoring
        
        return -loglike


class Normal(ReliabilityDistribution):
    r"""Normal lifetime, parameterised by mean :math:`\mu` and standard
    deviation :math:`\sigma`.

    These are ``scipy``'s ``loc`` and ``scale``, so a fit drops straight into a
    frozen distribution::

        res  = Normal().fit(ti, p0=[5.0, 1.0])
        dist = Normal()(*res.params)          # loc=mu, scale=sigma

    The support is the whole real line, unlike the other lifetimes here: the
    distribution is *not* truncated at zero. That keeps the textbook formulas
    exact, at the cost of a probability :math:`\Phi(-\mu/\sigma)` of a
    negative lifetime, which should be negligible for the model to make
    sense (about :math:`3\times10^{-7}` for :math:`\mu/\sigma = 5`).
    """

    #: mu is unbounded, sigma is positive.
    parameter_transform = Composite([Identity(), Log()])
    parameter_names = ("mu", "sigma")

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.a = -np.inf

    def _pdf(self,x):
        return stats.norm.pdf(x)

    def _cdf(self,x):
        return stats.norm.cdf(x)

    def _sf(self,x):
        return stats.norm.sf(x)

    def _ppf(self,q):
        return stats.norm.ppf(q)

    def _logpdf(self,x):
        return stats.norm.logpdf(x)

    def _logsf(self,x):
        return stats.norm.logsf(x)

    @staticmethod
    def _observed_mask(ti,observed):
        if isinstance(observed,str) and observed == "all":
            return np.ones(ti.shape,dtype=bool)
        return np.asarray(observed) == 1

    def nnlf(self,p,ti,observed="all"):
        """Right-censored negative log-likelihood in ``(mu, sigma)``."""
        mu, sigma = float(p[0]), float(p[1])
        ti = np.asarray(ti,dtype=float)
        obs = self._observed_mask(ti,observed)
        loglike = np.sum(self.logpdf(ti[obs],mu,sigma)) + \
            np.sum(self.logsf(ti[~obs],mu,sigma))
        return -loglike

    def nnlf_gradient(self,p,ti,observed="all"):
        r"""Analytic score of :meth:`nnlf`.

        With :math:`z = (t-\mu)/\sigma` and the inverse Mills ratio
        :math:`\lambda(z) = \phi(z)/(1-\Phi(z))`,

        .. math::
            \frac{\partial\ell}{\partial\mu}
              = \frac{1}{\sigma}\Big(\sum_{\text{obs}} z_i
                + \sum_{\text{cens}} \lambda(z_i)\Big),\qquad
            \frac{\partial\ell}{\partial\sigma}
              = \frac{1}{\sigma}\Big(\sum_{\text{obs}} (z_i^2-1)
                + \sum_{\text{cens}} z_i\,\lambda(z_i)\Big).

        Returned negated, to match :meth:`nnlf`.
        """
        mu, sigma = float(p[0]), float(p[1])
        ti = np.asarray(ti,dtype=float)
        obs = self._observed_mask(ti,observed)
        z = (ti - mu)/sigma
        zo, zc = z[obs], z[~obs]
        lam = np.exp(stats.norm.logpdf(zc) - stats.norm.logsf(zc))
        dmu = (np.sum(zo) + np.sum(lam))/sigma
        dsigma = (np.sum(zo**2 - 1) + np.sum(zc*lam))/sigma
        return -np.array([dmu, dsigma])
