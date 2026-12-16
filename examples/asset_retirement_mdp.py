"""When to retire a degrading asset: optimal stopping with absorbing states.

An asset that will not be replaced (say, a pump on a plant due to close)
wears as it operates. Each month its owner either keeps it running, earning
an operating margin that falls as it wears, or retires it and sells it for a
salvage value that also falls with wear. If wear reaches the failure limit
first, the asset fails: it earns no salvage and the failure costs C_f.

Model (one decision per month; money in k$):

* State: wear x on the grid 0, 0.1, ..., 19.9 mm, plus two absorbing states,
  "failed" and "retired". The asset fails when wear reaches L = 20 mm.
* Wear: homogeneous gamma process with shape rate a = 0.5 per month and
  scale 1 mm (mean 0.5 mm per month, standard deviation 0.71 mm over a
  month). Transitions between grid cells come from
  ``markov_discretization.transition_matrix``; the probability of failing
  within the month is the exact first-passage probability, and the top
  operating cell stops at L.
* Actions: operate, or retire.
* Rewards: operating for a month earns R_0 - k x, minus C_f times the
  probability of failing during the month; retiring earns the salvage value
  v(x) = V_0 - k_v x and ends the process. "failed" and "retired" earn
  nothing.

Wear never decreases and reaches L with probability one, so every policy
ends in "failed" or "retired". With no horizon and discount = 1,
``solve(None, 1.0)`` therefore returns gain g = 0, and V is the expected
total reward over the rest of the asset's life (notes, Sec. 4.3 and 6.3).

The script:

1. builds the model and solves it with ``solve(None, 1.0)``;
2. checks V* against an exact backward sweep over wear that does not use the
   MDP solver: since wear never decreases, P is upper triangular and
   V(x_i) = max{ v(x_i), (r(x_i) + sum_{j>i} P_ij V(x_j)) / (1 - P_ii) };
3. prints the retirement threshold (a control limit), the probability of
   failing before retirement and the expected operating life;
4. compares control limits from early retirement to run-to-failure, and
   plots the value of operating and of retiring against wear, and the
   expected total reward against the control limit.

Run this file directly, or with ``python examples/asset_retirement_mdp.py``.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib.pyplot as plt
import numpy as np

from maintkit.gamma_process import HomogeneousGammaProcess
from maintkit.markov_discretization import transition_matrix
from maintkit.mdp import MDP

# ---- parameters
L = 20.0                                      # failure limit (mm)
GRID = np.round(np.arange(0.0, L, 0.1), 6)    # operating wear levels x_i (mm)
n = GRID.size
WEAR = HomogeneousGammaProcess(a=0.5, theta=1.0)   # wear per month: mean 0.5 mm, sd 0.71 mm

R_0, K_R = 10.0, 0.3         # operating margin R_0 - K_R x (k$/month)
V_0, K_V = 100.0, 4.0        # salvage value V_0 - K_V x (k$)
C_F = 300.0                  # cost of a failure (k$)

FAILED, RETIRED = n, n + 1
OPERATE, RETIRE = 0, 1
ACTIONS = ["operate", "retire"]
STATES = [f"{x:g} mm" for x in GRID] + ["failed", "retired"]


def build_model():
    """The MDP, plus the operating transitions, failure probabilities and rewards used by the checks."""
    P_op = transition_matrix(lambda x, s: WEAR.transition_distribution(x, 1.0, s), GRID)
    p_fail = WEAR.first_passage_cdf(L, 1.0, GRID)      # P(wear reaches L within the month)
    P_op[:, -1] -= p_fail                              # the top cell ends at L; the rest is failure

    S = n + 2
    P = np.zeros((S, 2, S))
    r = np.zeros((S, 2))
    P[:n, OPERATE, :n] = P_op
    P[:n, OPERATE, FAILED] = p_fail
    r[:n, OPERATE] = R_0 - K_R * GRID - C_F * p_fail
    P[:n, RETIRE, RETIRED] = 1.0
    r[:n, RETIRE] = V_0 - K_V * GRID
    admissible = np.ones((S, 2), dtype=bool)
    for z in (FAILED, RETIRED):                        # absorbing, zero reward; only "operate" (a no-op)
        P[z, OPERATE, z] = 1.0
        admissible[z, RETIRE] = False
    mdp = MDP(P, r, admissible, states=STATES, actions=ACTIONS)
    return mdp, P_op, r[:n, OPERATE], r[:n, RETIRE]


def backward_sweep(P_op, r_operate, salvage):
    """V* by one sweep from the most worn state down; needs P_op upper triangular."""
    V = np.zeros(n)
    for i in range(n - 1, -1, -1):
        operate = (r_operate[i] + P_op[i, i + 1:] @ V[i + 1:]) / (1.0 - P_op[i, i])
        V[i] = max(salvage[i], operate)
    return V


def control_limit(limit):
    """Retire as soon as wear is at least ``limit`` (limit >= L: run to failure)."""
    policy = np.full(n + 2, OPERATE)
    policy[:n][GRID >= limit] = RETIRE
    return policy


def outcomes(mdp, policy):
    """From new: expected total reward, P(failing before retirement), expected months operated."""
    g, h = mdp.evaluate(policy, None, 1.0)
    assert np.allclose(g, 0.0)                         # every policy ends in failed or retired
    absorb = mdp.induced_chain(policy).absorption()
    classes = [list(c) for c in absorb.closed_classes]
    p_fail = absorb.class_probabilities[0, classes.index([FAILED])]
    p_retire = absorb.class_probabilities[0, classes.index([RETIRED])]
    months = absorb.expected_steps[0] - p_retire       # the retirement step is not a month of operation
    return h[0][0], p_fail, months


def main():
    mdp, P_op, r_operate, salvage = build_model()
    print(f"Model: {mdp}")
    assert np.allclose(np.tril(P_op, -1), 0.0)         # wear never decreases

    # ---- 1. solve
    sol = mdp.solve(None, 1.0)
    print(f"policy iteration: {sol.iterations} iterations; max |gain| = {np.abs(sol.g).max():.1e}")

    # ---- 2. independent check
    V_check = backward_sweep(P_op, r_operate, salvage)
    print(f"max |V - backward sweep| = {np.abs(sol.V[0][:n] - V_check).max():.1e}\n")

    # ---- 3. the optimal policy
    retire = sol.policy[0][:n] == RETIRE
    assert np.all(np.diff(retire.astype(int)) >= 0), "not a control limit"
    threshold = GRID[retire.argmax()]
    value, p_fail, months = outcomes(mdp, sol.policy[0])
    print("--- Optimal policy")
    print(f"retire when wear reaches {threshold:g} mm (failure limit {L:g} mm)")
    print(f"from new: expected total reward {value:.1f} k$, P(fail before retirement) {p_fail:.3f}, "
          f"expected operating life {months:.1f} months\n")

    # ---- 4. control limits compared
    print("--- Control limits, from new")
    print(f"{'retire at':>14} {'reward (k$)':>12} {'P(fail)':>8} {'months':>7}")
    for limit in (8.0, 12.0, 15.0, threshold, 18.0, L):
        name = "run to failure" if limit >= L else f"{limit:g} mm"
        v, pf, m = outcomes(mdp, control_limit(limit))
        print(f"{name:>14} {v:12.1f} {pf:8.3f} {m:7.1f}")

    limits = np.arange(2.0, L + 0.01, 0.2)
    sweep = np.array([outcomes(mdp, control_limit(x)) for x in limits])

    # ---- plots
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(GRID, sol.Q[0][:n, OPERATE], label="operate this month, then optimally")
    axes[0].plot(GRID, salvage, label="retire (salvage value)")
    axes[0].axvline(threshold, color="k", ls=":", lw=1)
    axes[0].set_xlabel("wear (mm)")
    axes[0].set_ylabel("expected total reward (k$)")
    axes[0].set_title(f"Value of each action; retire from {threshold:g} mm")
    axes[0].legend()
    axes[1].plot(limits, sweep[:, 0], color="C0")
    axes[1].axvline(threshold, color="k", ls=":", lw=1)
    axes[1].set_xlabel("control limit: retire at wear (mm)")
    axes[1].set_ylabel("expected total reward from new (k$)", color="C0")
    twin = axes[1].twinx()
    twin.plot(limits, sweep[:, 1], color="C3")
    twin.set_ylabel("P(fail before retirement)", color="C3")
    axes[1].set_title("Control limits")
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
