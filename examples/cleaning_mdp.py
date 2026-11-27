"""Condition-based cleaning of solar collectors with a finite-horizon MDP.

Implements the model of H. Truong Ba, M.E. Cholette, R. Wang, P. Borghesani,
L. Ma and T.A. Steinberg, "Optimal condition-based cleaning of solar power
collectors", Solar Energy 157 (2017) 762-777. Equation numbers refer to the
paper.

Model (one decision per day, 365-day years, 10-year horizon):

* State: discretised reflectivity loss S_k on the grid 0, 0.002, ..., 0.5.

* Actions: 0 = do nothing, 1 = clean (perfect, at the end of the day:
  S_{k+1} = 0, Eq. 5).

* Do nothing: with probability p_R(t_k) it rains (>= 8 mm) and the loss is
  reset to a Weibull-distributed level independent of the current one
  (Eq. 21); otherwise the loss grows by a gamma-process increment (Eq. 15).
  Together, Eq. 2.

* Daily cost C_k(s, a) = E{H(t_k)} s + C_cl a (Eq. 10), where H is the
  potential revenue per m^2 at full reflectivity (Eq. 22). The terminal cost
  is E{H(t_K)} s (Section 2.4). The expected cost is minimised by backward
  induction (Eq. 12-13).

The script solves the model with rain (CBC-rain) and with p_R = 0
(CBC-no-rain), evaluates both policies exactly in the model with rain, plots
the cleaning thresholds (Fig. 11) and the probability of cleaning (Fig. 12),
and repeats the comparison for scaled rain probabilities (Fig. 15-16) and
other cleaning costs (Section 5.4.1). Costs and cleans are annual averages
over the ten years, starting clean, without the terminal cost.

"""
# %%
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.io as sio

from maintkit.markov_discretization import transition_matrix
from maintkit.distributions import Weibull
from maintkit.gamma_process import HomogeneousGammaProcess
from maintkit.mdp import MDP
from maintkit.time_indexed import TimeIndexed

DATA = ROOT / "examples" / "cleaning_mdp"

# ---- parameters (Section 5.4)
GRID = np.round(np.arange(0.0, 0.5 + 1e-9, 0.002), 6)   # reflectivity-loss states s_i
S = GRID.size
DAYS = 365                         # days per year (no leap days)
YEARS = 10
K = YEARS * DAYS                   # decision epochs
C_CLEAN = 0.015                    # AUD/m^2 per cleaning

# Soiling: gamma process with shape 4 per day and scale 0.001, a mean loss of
# 0.004 per day.
SOILING = HomogeneousGammaProcess(a=4.0, theta=0.001)
# Loss after rain: Weibull with shape 0.471 and scale 4.5e-3 (mean 0.01,
# standard deviation 0.02). The paper prints the two labels the other way round.
RAIN_LEVEL = Weibull()(0.471, scale=4.5e-3)

P_SOIL = transition_matrix(lambda x, s: SOILING.transition_distribution(x, 1.0, s), GRID)  # Eq. 15
P_RAIN = transition_matrix(lambda x, s: RAIN_LEVEL.cdf(x), GRID)                       # Eq. 21
P_CLEAN = np.zeros((S, S))
P_CLEAN[:, 0] = 1.0

# ---- data
H = sio.loadmat(DATA / "OptPrice.mat")["avgPriceDay"].ravel()[:K].reshape(YEARS, DAYS).mean(axis=0)
rate = pd.read_excel(DATA / "Rain.xlsx", sheet_name="Brisbane")["Ave. (day)"]
p_rain = 1.0 - np.exp(-rate.to_numpy(dtype=float)[:DAYS])             # Eq. 18-19, dt = 1 day
terminal = H[K % DAYS] * GRID                                          # V_K(s) = E{H(t_K)} s


def solve(p_rain, c_clean=C_CLEAN):
    """The cleaning MDP for daily rain probabilities ``p_rain`` (365,), and its optimal policy."""
    r = H[:, None, None] * GRID[None, :, None] + c_clean * np.array([0.0, 1.0])   # (365, S, 2), Eq. 10
    if np.all(p_rain == 0):
        P = np.stack([P_SOIL, P_CLEAN], axis=1)                          # constant
    else:
        P = np.empty((DAYS, S, 2, S))
        P[:, :, 0, :] = p_rain[:, None, None] * P_RAIN + (1 - p_rain)[:, None, None] * P_SOIL  # Eq. 2
        P[:, :, 1, :] = P_CLEAN                                          # Eq. 5
        P = TimeIndexed.periodic(P)
    mdp = MDP(P, TimeIndexed.periodic(r), sense="min", states=GRID, actions=("nothing", "clean"))
    return mdp, mdp.solve(K, terminal=terminal).policy


def evaluate(mdp, policy, c_clean=C_CLEAN):
    """Exact performance of ``policy`` in ``mdp``, starting clean.

    Returns the expected annual cost and number of cleans, the probability
    of cleaning on each day (K,), and the loss threshold at which the policy
    cleans on each day (K,; nan if it never cleans).
    """
    cleans = policy.window(0, K) == 1                                    # (K, S)
    if np.any(np.diff(cleans.astype(int), axis=1) < 0):
        print("  note: the policy is not a control limit on some days")
    D = mdp.distribution(policy, np.eye(S)[0], K)[:-1]                   # state distribution per day
    p_clean = (D * cleans).sum(axis=1)
    cost = np.sum(np.tile(H, YEARS) * (D @ GRID) + c_clean * p_clean)
    threshold = np.where(cleans.any(axis=1), GRID[cleans.argmax(axis=1)], np.nan)
    return cost / YEARS, p_clean.sum() / YEARS, p_clean, threshold


# %% solve with and without rain, evaluate both with rain
mdp, policy_rain = solve(p_rain)
_, policy_dry = solve(np.zeros(DAYS))
results = {"CBC considering rain": evaluate(mdp, policy_rain),
           "CBC without rain": evaluate(mdp, policy_dry)}
# del mdp

print(f"States: {S}, horizon {K} days, C_cl = {C_CLEAN} AUD/m^2, mean E{{H}} {H.mean():.4f} AUD/m^2/day")
print(f"{'policy':>22} {'cost AUD/m^2/yr':>16} {'cleans/yr':>10}")
for name, (cost, n_clean, _, _) in results.items():
    print(f"{name:>22} {cost:16.4f} {n_clean:10.2f}")
saving = 1 - results["CBC considering rain"][0] / results["CBC without rain"][0]
print(f"Considering rain saves {saving:.1%}")

# %% plots: thresholds (Fig. 11) and probability of cleaning (Fig. 12)
day = np.arange(DAYS) + 1
fig, axes = plt.subplots(3, 1, figsize=(9, 9), sharex=True)
axes[0].plot(day, H, color="C2")
axes[0].set_ylabel("E{H} (AUD/m$^2$/day)", color="C2")
ax_r = axes[0].twinx()
ax_r.plot(day, p_rain, color="C0", lw=0.8)
ax_r.set_ylabel("p$_R$", color="C0")
axes[0].set_title("Expected potential revenue and probability of rain")
for name, (_, _, p_clean, threshold) in results.items():
    axes[1].step(day, threshold[:DAYS], where="mid", label=name)
    axes[2].plot(day, p_clean.reshape(YEARS, DAYS).mean(axis=0), label=name)
axes[1].set_ylabel("loss threshold")
axes[1].set_title("Reflectivity loss that triggers cleaning, first year (Fig. 11)")
axes[1].legend()
axes[2].set_ylabel("Pr(clean)")
axes[2].set_xlabel("day of year")
axes[2].set_title("Probability of cleaning, averaged over the ten years (Fig. 12)")
axes[2].legend()
fig.tight_layout()

fig, ax = plt.subplots(figsize=(9, 3.5))
for name, (_, _, _, threshold) in results.items():
    ax.plot(np.arange(K) / DAYS, threshold, lw=0.7, label=name)
ax.set_xlabel("year")
ax.set_ylabel("loss threshold")
ax.set_title("Thresholds over the whole horizon")
ax.legend()
fig.tight_layout()

# %% scaled rain probabilities (Fig. 15-16) and cleaning costs (Section 5.4.1)
header = f"{'CBC rain':>9} {'CBC no rain':>12} {'saving':>7} {'cleans rain':>12} {'cleans no rain':>15}"

print("\nRain probabilities scaled (AUD/m^2/yr):")
print(f"{'scale':>6} {header}")
fig, ax = plt.subplots(figsize=(9, 3.5))
for scale in (0.0, 0.25, 0.5, 1.0, 1.5, 2.5):
    mdp, policy = solve(np.clip(scale * p_rain, 0.0, 1.0))
    rain, dry = evaluate(mdp, policy), evaluate(mdp, policy_dry)
    del mdp
    print(f"{scale:6.2f} {rain[0]:9.4f} {dry[0]:12.4f} {1 - rain[0] / dry[0]:7.1%} {rain[1]:12.2f} {dry[1]:15.2f}")
    ax.step(day, rain[3][:DAYS], where="mid", label=f"{scale:.0%} rain")
ax.set_xlabel("day of year")
ax.set_ylabel("loss threshold")
ax.set_title("First-year thresholds with scaled rain probabilities (Fig. 16)")
ax.legend(ncol=3)
fig.tight_layout()

print("\nCleaning cost (AUD/m^2/yr):")
print(f"{'C_cl':>6} {header}")
for c_clean in (0.005, 0.01, 0.015, 0.02, 0.03, 0.05):
    _, policy_dry_c = solve(np.zeros(DAYS), c_clean)
    mdp, policy = solve(p_rain, c_clean)
    rain, dry = evaluate(mdp, policy, c_clean), evaluate(mdp, policy_dry_c, c_clean)
    del mdp
    print(f"{c_clean:6.3f} {rain[0]:9.4f} {dry[0]:12.4f} {1 - rain[0] / dry[0]:7.1%} {rain[1]:12.2f} {dry[1]:15.2f}")

plt.show()
