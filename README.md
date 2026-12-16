# maintkit

Reliability analysis and maintenance optimization toolkit.

`maintkit` collects failure-time modelling, recurrent-event (Poisson process)
models, imperfect-maintenance models, degradation (Wiener and gamma process) models, maintenance
optimization, and nonparametric estimators / probability plotting into a single
installable Python package. It builds on `scipy.stats`, adding censoring-aware
maximum-likelihood fitting and reliability-specific methods (reliability,
hazard, conditional reliability, confidence bounds).

## Installation

```bash
pip install -e .
```

Requires Python >= 3.9. Dependencies (`numpy`, `scipy`, `matplotlib`,
`numdifftools`) are installed automatically.

## Quick start

```python
import numpy as np
import maintkit as mk

# Weibull MLE with right-censoring
ti = np.array([12., 45., 88., 90., 110., 130.])
observed = np.array([1, 1, 1, 0, 1, 0])          # 0 = right-censored
res = mk.Weibull().fit(ti, p0=[80., 1.5], observed=observed)
eta_hat, beta_hat = res.params
print(res.summary())                              # estimates, std errors, CIs

# Nonparametric CDF estimate (Kaplan-Meier)
t, F, lb, ub = mk.kaplan_meier(ti, observed, plot=False)

# Recurrent events: fit a power-law NHPP across several assets
model = mk.PowerLawNHPP(a=0.02, b=1.5)
event_times = [[10., 40., 95.], [22., 60.]]       # one list per asset
res = model.fit(event_times, truncation_times=[100., 100.])
a_hat, b_hat = res.params
```

## Examples

Scripts run from the repository root, e.g. `python examples/goalie_mdp.py`.

| Example | What it shows |
|---|---|
| `reliability_and_mle_examples.ipynb` | Exponential, Poisson and Weibull calculations; empirical CDFs, Kaplan–Meier, Weibull MLE with censoring, and graphical Weibull fitting. |
| `maintenance_optimization_examples.ipynb` | Optimal age-based replacement interval for a Weibull component (`IntervalReplacement`). |
| `gamma_examples.py` | Gamma lifetimes and gamma-process degradation (homogeneous, power-law and custom), including the lifetime implied by a failure threshold. |
| `mdp_finite_horizon_demo.py` | Finite-horizon maintenance MDP with seasonal (periodic) degradation: backward induction, comparison with simple rules, Monte Carlo check. |
| `cleaning_mdp.py` | Condition-based cleaning of solar collectors (Truong Ba et al., 2017): a 365-day periodic MDP built with `markov_discretization`. |
| `goalie_mdp.py` | When to pull the goalie in ice hockey (Puterman & Chan, Sec. 3.10.1): a finite-horizon MDP solved by backward induction. |
| `asset_retirement_mdp.py` | When to retire a wearing asset: optimal stopping with absorbing "failed" and "retired" states, checked against an exact backward sweep. |


## Package layout

```
src/maintkit/
    distributions.py            # Exponential, Weibull, Normal, ReliabilityFromHazard + frozen wrappers
    poisson_process.py          # PoissonProcess, HomogeneousPoissonProcess, PowerLawNHPP
    renewal.py                  # RenewalProcess (renewal function)
    imperfect_maintenance.py    # ProportionalAgeReduction
    maintenance_optimization.py # BlockReplacement, AgeReplacement (IntervalReplacement, deprecated)
    probability_plotting.py     # ecdf, kaplan_meier, empirical_mean_cumulative_function, Weibull plots
    wiener.py                   # Wiener, RegulatedBrownianMotion degradation models
    gamma_process.py            # GammaProcess, HomogeneousGammaProcess, PowerLawGammaProcess, CustomGammaProcess
    time_indexed.py             # TimeIndexed: constant, periodic or finite time-varying parameters
    markov_chain.py             # MarkovChain, AbsorptionResult: propagation, simulation, class and absorption analysis
    markov_discretization.py    # transition_matrix, cell_probabilities: grid approximations of continuous transitions
    mdp.py                      # MDP, MDPSolution: finite-horizon, discounted and average-reward solvers
    inference.py                # fit_mle, FitResult -- the shared MLE machinery
    transforms.py               # Log, Logit, Composite parameter transforms
    utilities.py                # small shared helpers
tests/                          # pytest regression + core tests
examples/                       # Jupyter notebooks and scripts
legacy/matlab/                  # original MATLAB implementation (deprecated)
```

## Tests

```bash
pip install -e ".[test]"
pytest
```

## Development setup

Notebook outputs are stripped automatically on commit, so `examples/*.ipynb`
produce clean diffs. Enable the hooks once per clone:

```bash
pip install -e ".[dev]"
pre-commit install
```

To strip outputs from all notebooks right now (one-time cleanup):

```bash
pre-commit run nbstripout --all-files
```

Outputs are removed only from what git records; your working copy is rewritten
in place, so re-run the notebook if you want to keep viewing results locally.

## Notes
- The MATLAB code under `legacy/matlab/` is retained for reference only and is
  no longer maintained.
