"""maintkit: reliability analysis and maintenance optimization toolkit.

Public API groups:

* Failure-time distributions with censoring-aware MLE
  (``Exponential``, ``Weibull``, ``Normal``, ``ReliabilityFromHazard``).
* Recurrent-event (Poisson process) models
  (``PoissonProcess``, ``HomogeneousPoissonProcess``, ``PowerLawNHPP``).
* Imperfect maintenance models (``ProportionalAgeReduction``).
* Renewal processes (``RenewalProcess``).
* Maintenance optimization (``BlockReplacement``, ``AgeReplacement``;
  ``IntervalReplacement`` is deprecated).
* Nonparametric estimators and probability plotting
  (``ecdf``, ``kaplan_meier``, ``empirical_mean_cumulative_function``,
  ``weibull_probability_plot``).
* Degradation models (``Wiener``, ``RegulatedBrownianMotion``,
  ``GammaProcess``, ``HomogeneousGammaProcess``, ``PowerLawGammaProcess``,
  ``CustomGammaProcess``).
* Markov chains and Markov decision processes (``TimeIndexed``,
  ``MarkovChain``, ``MDP``), and finite-state discretisation of
  continuous transitions (``markov_discretization``).
"""

from maintkit.distributions import (
    ReliabilityDistribution,
    ReliabilityDistributionFrozen,
    ReliabilityFromHazard,
    Exponential,
    Weibull,
    Normal,
)
from maintkit.poisson_process import (
    PoissonProcess,
    HomogeneousPoissonProcess,
    PowerLawNHPP,
)
from maintkit.imperfect_maintenance import ProportionalAgeReduction
from maintkit.renewal import RenewalProcess
from maintkit.maintenance_optimization import (
    BlockReplacement,
    AgeReplacement,
    IntervalReplacement,
)
from maintkit.probability_plotting import (
    ecdf,
    kaplan_meier,
    empirical_mean_cumulative_function,
    weibull_probability_plot,
    weibull_reliability_confidence_interval,
)
from maintkit.wiener import Wiener, RegulatedBrownianMotion
from maintkit.gamma_process import (
    GammaProcess,
    HomogeneousGammaProcess,
    PowerLawGammaProcess,
    CustomGammaProcess,
)
from maintkit.inference import (
    FitResult,
    ConvergenceWarning,
    fit_mle,
    result_at,
    result_from_covariance,
    hessian_at,
)
from maintkit.transforms import Transform, Identity, Log, Logit, Composite
from maintkit.time_indexed import TimeIndexed
from maintkit.markov_chain import MarkovChain, AbsorptionResult
from maintkit.mdp import MDP, MDPSolution
from maintkit import markov_discretization

__version__ = "0.3.0"

__all__ = [
    "ReliabilityDistribution",
    "ReliabilityDistributionFrozen",
    "ReliabilityFromHazard",
    "Exponential",
    "Weibull",
    "Normal",
    "PoissonProcess",
    "HomogeneousPoissonProcess",
    "PowerLawNHPP",
    "ProportionalAgeReduction",
    "RenewalProcess",
    "BlockReplacement",
    "AgeReplacement",
    "IntervalReplacement",
    "ecdf",
    "kaplan_meier",
    "empirical_mean_cumulative_function",
    "weibull_probability_plot",
    "weibull_reliability_confidence_interval",
    "Wiener",
    "RegulatedBrownianMotion",
    "GammaProcess",
    "HomogeneousGammaProcess",
    "PowerLawGammaProcess",
    "CustomGammaProcess",
    "FitResult",
    "ConvergenceWarning",
    "fit_mle",
    "result_at",
    "result_from_covariance",
    "hessian_at",
    "Transform",
    "Identity",
    "Log",
    "Logit",
    "Composite",
    "TimeIndexed",
    "MarkovChain",
    "AbsorptionResult",
    "MDP",
    "MDPSolution",
    "markov_discretization",
    "__version__",
]
