"""Finite-horizon maintenance MDP with seasonal degradation.

A component is inspected monthly and its condition graded 0 (new) to 4
(failed). Each month the planner chooses to do nothing, repair, or replace.
Degradation is faster in the wet season (November to April), so the
transition matrices repeat with a 12-month period. We plan over 24 months
starting in July, with a terminal cost for the condition the component is
left in.

The script:

1. builds the model with periodic transitions and admissibility constraints,
2. solves it by backward induction and prints the policy month by month,
3. compares the optimal policy with two simple rules (run to failure, and
   replace at "severe") on expected cost and failures,
4. checks the optimal cost by Monte Carlo simulation of the induced chain,
5. plots the policy and the probability of being failed over the horizon.

Modelling simplification: repair and replacement take effect immediately and
the component does not degrade further in the month of the intervention.

Run this file directly, or with ``python examples/mdp_finite_horizon_demo.py``.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib.pyplot as plt
import numpy as np

from maintkit.mdp import MDP
from maintkit.time_indexed import TimeIndexed

rng = np.random.default_rng(0)

STATES = ["new", "minor", "moderate", "severe", "failed"]
ACTIONS = ["nothing", "repair", "replace"]
S, A = len(STATES), len(ACTIONS)
FAILED = STATES.index("failed")
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
          "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
WET = {0, 1, 2, 3, 10, 11}               # Nov-Apr, as month indices 0 = Jan


# ============================================================ the model

def degradation_matrix(stay, jump2):
    """Do-nothing transitions: stay with ``stay[i]``, jump two grades with
    ``jump2[i]``, otherwise one grade. Failed is absorbing without action."""
    P = np.zeros((S, S))
    for i in range(S - 1):
        two = jump2[i] if i + 2 < S else 0.0
        P[i, i] = stay[i]
        P[i, min(i + 2, S - 1)] += two
        P[i, i + 1] += 1.0 - stay[i] - two
    P[FAILED, FAILED] = 1.0
    return P


def build_model():
    dry = degradation_matrix(stay=[0.90, 0.85, 0.80, 0.70], jump2=[0.00, 0.01, 0.02, 0.00])
    wet = degradation_matrix(stay=[0.80, 0.70, 0.60, 0.50], jump2=[0.02, 0.05, 0.08, 0.00])

    repair = np.zeros((S, S))
    repair[:, STATES.index("minor")] = 1.0      # repair restores to "minor" wear
    replace = np.zeros((S, S))
    replace[:, STATES.index("new")] = 1.0       # replacement restores to new

    # P[s, a, s'] for each month: actions are the second axis
    P = TimeIndexed.periodic([
        np.stack([wet if m in WET else dry, repair, replace], axis=1) for m in range(12)
    ])

    # Monthly costs (k$), so the model minimises (sense="min"). Doing nothing
    # while failed is lost production; replacing a failed unit carries a
    # corrective-work premium.
    costs = np.array([
        #  nothing  repair  replace
        [   0.0,    np.nan,  10.0],   # new
        [   0.0,    np.nan,  10.0],   # minor (repair would do nothing)
        [   0.0,     7.0,    10.0],   # moderate
        [   0.5,     8.0,    10.0],   # severe: reduced output
        [  40.0,    np.nan,  25.0],   # failed: cannot be repaired, only replaced
    ])
    admissible = ~np.isnan(costs)

    return MDP(P, costs, admissible, sense="min", states=STATES, actions=ACTIONS)


HORIZON = 24                     # months
T0 = MONTHS.index("Jul")         # the model's month 0 is January; we start in July
DISCOUNT = 0.99                  # per month
TERMINAL = np.array([0.0, 0.0, 1.0, 3.0, 15.0])   # cost of the condition we hand over


# ============================================================ analysis

def print_policy(policy):
    """One row per state, one column per month of the horizon."""
    symbol = {0: ".", 1: "R", 2: "X"}
    header = " ".join(MONTHS[(T0 + k) % 12][0] for k in range(HORIZON))
    print(f"{'':>10}  {header}")
    for i, name in enumerate(STATES):
        row = " ".join(symbol[policy[k][i]] for k in range(HORIZON))
        print(f"{name:>10}  {row}")
    print("  . nothing   R repair   X replace   (columns are months from July)")


def expected_failures(mdp, policy, start):
    """Expected number of transitions into the failed state over the horizon."""
    chain = mdp.induced_chain(policy, t0=T0)
    pi = chain.distribution(start, HORIZON)
    working = np.arange(S) != FAILED
    return sum(pi[k, working] @ chain.transitions[k][working, FAILED] for k in range(HORIZON)), pi


def main():
    mdp = build_model()
    print(f"Model: {mdp}")
    print(f"Joint period of the model: {mdp.period} months\n")

    sol = mdp.solve(HORIZON, DISCOUNT, TERMINAL, t0=T0)
    print("--- 1. Optimal policy over the horizon")
    print_policy(sol.policy)

    print("\n--- 2. Optimal versus simple rules, starting from a new component")
    rules = {
        "optimal": sol.policy,
        "run to failure": np.array([0, 0, 0, 0, 2]),       # stationary: replace only when failed
        "replace at severe": np.array([0, 0, 0, 2, 2]),
    }
    start = STATES.index("new")          # index, for value arrays
    curves = {}
    print(f"{'policy':>20} {'expected cost':>15} {'expected failures':>19}")
    for name, rule in rules.items():
        cost = mdp.evaluate(rule, HORIZON, DISCOUNT, TERMINAL, t0=T0)[0, start]
        n_fail, pi = expected_failures(mdp, rule, "new")
        curves[name] = pi[:, FAILED]
        print(f"{name:>20} {cost:15.2f} {n_fail:19.3f}")

    print("\n--- 3. Monte Carlo check of the optimal expected cost")
    chain = mdp.induced_chain(sol.policy, t0=T0)
    paths = chain.simulate("new", HORIZON, n_paths=20000, rng=rng)
    step_costs = mdp.policy_rewards(sol.policy, t0=T0)     # r^pi_k: costs here
    discounts = DISCOUNT ** np.arange(HORIZON + 1)
    totals = sum(discounts[k] * step_costs[k][paths[:, k]] for k in range(HORIZON))
    totals = totals + discounts[HORIZON] * TERMINAL[paths[:, HORIZON]]
    se = totals.std(ddof=1) / np.sqrt(len(totals))
    print(f"backward induction: {sol.V[0, start]:.3f}")
    print(f"simulation:         {totals.mean():.3f} +/- {1.96 * se:.3f} (95% CI)")

    # ---------------------------------------------------------- plots
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True)
    rule_grid = sol.policy.window(0, HORIZON).T          # (S, horizon)
    cmap = plt.get_cmap("viridis", A)
    im = ax1.imshow(rule_grid, aspect="auto", cmap=cmap, vmin=-0.5, vmax=A - 0.5,
                    extent=(-0.5, HORIZON - 0.5, S - 0.5, -0.5))
    ax1.set_yticks(range(S), STATES)
    ax1.set_title("Optimal action by condition and month")
    cbar = fig.colorbar(im, ax=ax1, ticks=range(A))
    cbar.ax.set_yticklabels(ACTIONS)
    for k in range(HORIZON):
        if (T0 + k) % 12 in WET:
            ax2.axvspan(k - 0.5, k + 0.5, color="0.92", lw=0)
    for name, curve in curves.items():
        ax2.plot(np.arange(HORIZON + 1), curve, marker="o", ms=3, label=name)
    ax2.set_ylabel("P(failed)")
    ax2.set_title("Probability of being in the failed state (shaded: wet season)")
    ax2.set_xticks(range(0, HORIZON + 1, 3),
                   [MONTHS[(T0 + k) % 12] for k in range(0, HORIZON + 1, 3)])
    ax2.legend()
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
