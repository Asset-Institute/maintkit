"""When to pull the goalie in ice hockey: a finite-horizon MDP.

Implements the model of M.L. Puterman and T.C.Y. Chan, Introduction to Markov
Decision Processes (Cambridge University Press; pre-publication version,
2021), Section 3.10.1, which goes back to D.G. Morrison (1976) and
A.R. Washburn, "Still more on pulling the goalie", Interfaces 21(2) (1991)
59-64.

Team A trails Team B late in a game. Every h = 5 s, Team A's coach either
keeps the goalie in or pulls it for an extra attacker. At most one goal is
scored per interval, at NHL 2013-2020 rates (goals per 60 minutes):

* goalie in:     each team scores at 2.25, p = 2.25 / 720 = 0.003125;
* goalie pulled: Team A scores at 6.39,  q_A = 0.008875, and Team B scores
                 into the empty net at 19.16, q_B = 0.02661.

The state is the deficit d = (B's goals) - (A's goals). The objective is to
tie the game: d = 0 is absorbing, and d = G + 1 = 4 is treated as a lost
cause, also absorbing. There are N = M / h decision epochs, no stage rewards,
and a terminal reward of 1 at d = 0, so the value is the probability of
tying before time runs out. (The book's prose swaps which of p and q is the
"pulled" case and has a typo in one transition probability; the rates above
are unambiguous.)

The script solves the model by backward induction, prints the time at which
pulling becomes optimal for each deficit, compares the optimal policy with
pulling at fixed times, and plots the policy and the probability of tying.

Run this file directly, or with ``python examples/goalie_mdp.py``.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib.pyplot as plt
import numpy as np

from maintkit.mdp import MDP
from maintkit.time_indexed import TimeIndexed

# ---- parameters (Puterman and Chan, Sec. 3.10.1)
H = 5                          # seconds per decision epoch
M = 1200                       # seconds remaining when decisions start
N = M // H                     # decision epochs
G = 5                          # largest deficit at which pulling is considered
PER_INTERVAL = H / 3600        # goals per hour -> probability per interval
P_EVEN = PER_INTERVAL   # each team, goalie in
Q_A = 2.0 * PER_INTERVAL      # Team A, extra attacker
Q_B = 20.0 * PER_INTERVAL     # Team B, empty net

KEEP, PULL = 0, 1
ACTIONS = ["keep goalie", "pull goalie"]
TIED = (np.arange(G + 2) == 0).astype(float)    # terminal reward: 1 if tied
SECONDS_LEFT = (N - np.arange(N)) * H           # at decision epoch k


def build_model():
    """States d = 0, ..., G + 1; d = 0 (tied) and d = G + 1 (lost) are absorbing."""
    S = G + 2
    P = np.zeros((S, 2, S))
    admissible = np.zeros((S, 2), dtype=bool)
    for a, (p_a, p_b) in ((KEEP, (P_EVEN, P_EVEN)), (PULL, (Q_A, Q_B))):
        for d in range(1, G + 1):
            P[d, a, d - 1] = p_a
            P[d, a, d + 1] = p_b
            P[d, a, d] = 1.0 - p_a - p_b
            admissible[d, a] = True
    for d in (0, G + 1):
        P[d, KEEP, d] = 1.0
        admissible[d, KEEP] = True
    return MDP(P, np.zeros((S, 2)), admissible, actions=ACTIONS)


def pull_when(seconds_left):
    """Pull when down by d with at most ``seconds_left[d]`` seconds left (never if None)."""
    policy = np.full((N, G + 2), KEEP)
    for d, limit in seconds_left.items():
        if limit is not None:
            policy[SECONDS_LEFT <= limit, d] = PULL
    return TimeIndexed.finite(policy)


def main():
    mdp = build_model()
    print(f"Model: {mdp}\n")
    sol = mdp.solve(N, 1.0, TIED)                     # backward induction

    # ---- when to pull
    pull = np.array([sol.policy[k] for k in range(N)]) == PULL     # [epoch, deficit]
    print("--- Optimal time to pull the goalie")
    threshold = {}
    for d in range(1, G + 1):
        possible = SECONDS_LEFT >= d * H                   # a tie is still possible
        pulled = SECONDS_LEFT[pull[:, d] & possible]
        threshold[d] = pulled.max()
        single = np.array_equal(pull[:, d] & possible, (SECONDS_LEFT <= threshold[d]) & possible)
        print(f"down by {d}: pull with {threshold[d] // 60}:{threshold[d] % 60:02d} left "
              f"({'and keep it pulled' if single else 'not a single threshold'}); "
              f"P(tie) from {M // 60}:00 = {sol.V[0][d]:.4f}")

    # ---- the optimal policy against fixed rules, evaluated exactly
    print(f"\n--- Probability of tying from {M // 60}:00, by rule")
    rules = {
        "never pull": {d: None for d in range(1, G + 1)},
        "pull at 1:00": {d: 60 for d in range(1, G + 1)},
        "pull at 2:00": {d: 120 for d in range(1, G + 1)},
        "pull at 3:00": {d: 180 for d in range(1, G + 1)},
        "optimal": threshold,
    }
    print(f"{'rule':>14} " + " ".join(f"{'down ' + str(d):>8}" for d in range(1, G + 1)))
    curves = {}
    for name, limits in rules.items():
        V = mdp.evaluate(pull_when(limits), N, 1.0, TIED)          # (N + 1, G + 2)
        curves[name] = V[:N, 1]
        print(f"{name:>14} " + " ".join(f"{V[0, d]:8.4f}" for d in range(1, G + 1)))
    assert np.allclose(curves["optimal"], sol.V[:N, 1])          # the threshold rule is optimal

    # ---- plots
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    minutes = SECONDS_LEFT / 60
    for d in range(1, G + 1):
        axes[0].fill_between(minutes, d - 0.4, d + 0.4, where=pull[:, d],
                             step="mid", color="C3", alpha=0.6, lw=0)
    axes[0].set_yticks(range(1, G + 1))
    axes[0].set_xlim(minutes[0], 0)
    axes[0].set_xlabel("time remaining (min)")
    axes[0].set_ylabel("deficit (goals)")
    axes[0].set_title("Optimal policy: goalie pulled (shaded)")
    for name in ("never pull", "pull at 1:00", "pull at 3:00", "optimal"):
        axes[1].plot(minutes, curves[name], label=name)
    axes[1].set_xlim(minutes[0], 0)
    axes[1].set_xlabel("time remaining (min)")
    axes[1].set_ylabel("probability of tying")
    axes[1].set_title("Down by one goal")
    axes[1].legend()
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
