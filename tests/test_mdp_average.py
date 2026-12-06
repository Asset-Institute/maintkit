"""Tests for the average reward criterion in maintkit.mdp (``horizon=None, discount=1``).

Independent checks: the Laurent expansion of the discounted value,
``V_gamma = g / (1 - gamma) + h + O(1 - gamma)``, which pins down both the
gain and the normalisation of the bias (also for multichain and periodic
chains); long finite horizons; brute force over all stationary and periodic
policies; a linear program; the stationary embedding on (state, phase) pairs;
and small models with closed-form answers.
"""
import itertools
import warnings

import numpy as np
import pytest
from scipy.optimize import linprog

from maintkit.inference import ConvergenceWarning
from maintkit.mdp import MDP
from maintkit.time_indexed import TimeIndexed
from tests.test_mdp import maintenance_mdp, random_mdp_arrays
from tests.test_mdp_infinite import periodic_model, stationary_embedding


def multichain_mdp():
    """State 0 chooses between absorbing state 1 (reward 1) and state 2 (reward 2).

    Going to 1 pays 5 now, going to 2 pays 0: the gain-optimal choice is 2.
    State 3 is a second route into the same two classes. Under the optimal
    policy, g = (2, 1, 2, 2), and the bias is h = (0 - 2 + 0, 0, 0, 1 - 2 + 0).
    """
    P = np.zeros((4, 2, 4))
    P[0, 0, 1] = 1.0                   # 0 -> 1
    P[0, 1, 2] = 1.0                   # 0 -> 2
    P[1, :, 1] = 1.0
    P[2, :, 2] = 1.0
    P[3, 0, 1] = 1.0
    P[3, 1, 2] = 1.0
    r = np.array([[5.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 1.0]])
    return MDP(P, r)


def all_periodic_policies(mdp, N):
    """Every deterministic policy with period N (constant when N = 1), admissible or not."""
    S, A = mdp.n_states, mdp.n_actions
    for flat in itertools.product(range(A), repeat=N * S):
        yield TimeIndexed.periodic(np.array(flat).reshape(N, S))


def lp_gain(P, r):
    """Optimal gain of a communicating, reward-maximising stationary MDP by linear programming.

    minimise g  s.t.  g + h(s) >= r(s, a) + sum_s' P(s'|s, a) h(s')  for all s, a.
    """
    S, A, _ = P.shape
    rows, rhs = [], []
    for s in range(S):
        for a in range(A):
            row = np.r_[-1.0, P[s, a].copy()]
            row[1 + s] -= 1.0              # -(g + h(s) - P h) <= -r(s, a)
            rows.append(row)
            rhs.append(-r[s, a])
    res = linprog(np.r_[1.0, np.zeros(S)], A_ub=np.array(rows), b_ub=np.array(rhs),
                  bounds=[(None, None)] * (S + 1), method="highs")
    assert res.success
    return res.x[0]


# ---- evaluation ------------------------------------------------------------

@pytest.mark.parametrize("make, policy, t0", [
    (lambda: MDP(*random_mdp_arrays(5, 3, 0)), np.array([0, 1, 2, 0, 1]), 0),
    (multichain_mdp, np.array([0, 0, 0, 1]), 0),
    (maintenance_mdp, np.array([0, 0, 1, 1]), 0),
    (lambda: periodic_model(seed=30), TimeIndexed.periodic([[0, 1, 2, 0], [2, 2, 1, 0], [1, 0, 0, 2]]), 1),
    (lambda: periodic_model(seed=31), np.array([0, 1, 1, 2]), 2),
])
def test_evaluation_matches_laurent_expansion(make, policy, t0):
    # V_gamma = g / (1 - gamma) + h + O(1 - gamma), with h the bias (P* h = 0).
    # Richardson extrapolation over 1 - gamma = eps, 2 eps cancels the O(eps)
    # term (a smaller eps alone loses the digits of h to cancellation).
    mdp = make()
    g, h = mdp.evaluate(policy, None, 1.0, t0=t0)
    eps = 1e-4
    V1, V2 = (mdp.evaluate(policy, None, 1 - e, t0=t0) for e in (eps, 2 * eps))
    np.testing.assert_allclose(2 * eps * V1 - 2 * eps * V2, g, atol=1e-6)        # (1-gamma) V -> g
    np.testing.assert_allclose(2 * (V1 - g / eps) - (V2 - g / (2 * eps)), h, atol=1e-5)


def test_evaluation_equations_hold():
    # g_tau = P_tau g_{tau+1}, g_tau + h_tau = r_tau + P_tau h_{tau+1}, on every phase
    mdp = periodic_model(seed=32)
    A_pi = TimeIndexed.periodic([np.array([0, 1, 2, 0]), np.array([1, 1, 0, 2]), np.array([2, 0, 0, 1])])
    g, h = mdp.evaluate(A_pi, None, 1.0)
    s = np.arange(mdp.n_states)
    for tau in range(3):
        P_pi, r_pi = mdp.P[tau][s, A_pi[tau]], mdp.r[tau][s, A_pi[tau]]
        nxt = (tau + 1) % 3
        np.testing.assert_allclose(g[tau], P_pi @ g[nxt], atol=1e-12)
        np.testing.assert_allclose(g[tau] + h[tau], r_pi + P_pi @ h[nxt], atol=1e-10)


def test_evaluation_matches_long_finite_horizon():
    # Aperiodic chain, zero terminal reward: V_T = T g + (I - P^T) h -> T g + h
    mdp = MDP(*random_mdp_arrays(5, 3, 1))
    A_pi = np.array([2, 0, 1, 1, 0])
    g, h = mdp.evaluate(A_pi, None, 1.0)
    T = 400
    np.testing.assert_allclose(mdp.evaluate(A_pi, T, 1.0)[0] - T * g[0], h[0], atol=1e-9)


def test_evaluation_matches_stationary_distribution():
    # Irreducible chain: g = pi r^pi in every state
    mdp = MDP(*random_mdp_arrays(6, 2, 2, zero_frac=0.0))
    A_pi = np.array([0, 1, 1, 0, 1, 0])
    pi = mdp.induced_chain(A_pi).stationary_distribution()
    g, _ = mdp.evaluate(A_pi, None, 1.0)
    np.testing.assert_allclose(g[0], pi @ mdp.policy_rewards(A_pi)[0], rtol=1e-12)


def test_periodic_chain_closed_form():
    # The deterministic 2-cycle: g = 2, h = (-1/2, 1/2), although P^k never converges
    P = np.array([[[0.0, 1.0]], [[1.0, 0.0]]])
    mdp = MDP(P, np.array([[1.0], [3.0]]))
    g, h = mdp.evaluate(np.array([0, 0]), None, 1.0)
    np.testing.assert_allclose(g, [[2.0, 2.0]])
    np.testing.assert_allclose(h, [[-0.5, 0.5]])
    for method in ("policy_iteration", "value_iteration"):
        sol = mdp.solve(None, method=method, epsilon=1e-10)
        np.testing.assert_allclose(sol.g, [[2.0, 2.0]])
        np.testing.assert_allclose(sol.V, [[-0.5, 0.5]], atol=1e-12)


def test_multichain_gain_differs_by_state():
    mdp = multichain_mdp()
    g, h = mdp.evaluate(np.array([1, 0, 0, 0]), None, 1.0)
    np.testing.assert_allclose(g[0], [2.0, 1.0, 2.0, 1.0])
    np.testing.assert_allclose(h[0], [-2.0, 0.0, 0.0, 2.0])


# ---- optimisation ----------------------------------------------------------

@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_policy_iteration_beats_every_stationary_policy(seed):
    mdp = MDP(*random_mdp_arrays(4, 3, seed, zero_frac=0.6))    # sparse: often multichain
    sol = mdp.solve(None)
    best = np.max([mdp.evaluate(pol, None, 1.0)[0][0] for pol in all_periodic_policies(mdp, 1)], axis=0)
    np.testing.assert_allclose(sol.g[0], best, atol=1e-10)
    np.testing.assert_allclose(mdp.evaluate(sol.policy, None, 1.0)[0], sol.g)


def test_multichain_policy_iteration():
    sol = multichain_mdp().solve(None)
    np.testing.assert_array_equal(sol.policy[0][[0, 3]], [1, 1])
    np.testing.assert_allclose(sol.g[0], [2.0, 1.0, 2.0, 2.0])
    np.testing.assert_allclose(sol.V[0], [-2.0, 0.0, 0.0, -1.0])


def test_periodic_policy_iteration_beats_every_periodic_policy():
    P0, r0 = random_mdp_arrays(3, 2, 40, zero_frac=0.5)
    P1, r1 = random_mdp_arrays(3, 2, 41, zero_frac=0.5)
    mdp = MDP(TimeIndexed.periodic([P0, P1]), TimeIndexed.periodic([r0, r1]))
    sol = mdp.solve(None, t0=1)
    gains = np.array([mdp.evaluate(pol, None, 1.0, t0=1)[0] for pol in all_periodic_policies(mdp, 2)])
    np.testing.assert_allclose(sol.g, gains.max(axis=0), atol=1e-10)


@pytest.mark.parametrize("seed", [4, 5, 6])
def test_matches_linear_program(seed):
    P, r = random_mdp_arrays(6, 3, seed, zero_frac=0.0)
    sol = MDP(P, r).solve(None)
    np.testing.assert_allclose(sol.g, lp_gain(P, r), rtol=1e-9)


def test_optimality_equation_holds():
    # Unichain: g + h(s) = max_a { r(s, a) + sum_s' P(s'|s, a) h(s') }
    P, r = random_mdp_arrays(6, 3, 7, zero_frac=0.0)
    sol = MDP(P, r).solve(None)
    h = sol.V[0]
    np.testing.assert_allclose(sol.g[0], sol.g[0, 0])
    np.testing.assert_allclose(sol.g[0] + h, (r + P @ h).max(axis=1), atol=1e-10)
    np.testing.assert_allclose(sol.Q[0], r + P @ h)


@pytest.mark.parametrize("t0", [0, 2])
def test_periodic_matches_stationary_embedding(t0):
    mdp = periodic_model(seed=33)
    sol = mdp.solve(None, t0=t0)
    emb = stationary_embedding(mdp, t0).solve(None)
    np.testing.assert_allclose(sol.g, emb.g[0].reshape(3, 4), rtol=1e-10)
    np.testing.assert_allclose(sol.V, emb.V[0].reshape(3, 4), atol=1e-9)


def test_discounted_policies_converge_to_gain_optimal():
    # Blackwell: for gamma close to 1 the discounted-optimal policy is average-optimal
    mdp = periodic_model(seed=34)
    avg = mdp.solve(None)
    disc = mdp.solve(None, 1 - 1e-7)
    np.testing.assert_allclose(mdp.evaluate(disc.policy, None, 1.0)[0], avg.g, atol=1e-10)


def test_minimising_costs_is_maximising_negated_rewards():
    mdp = maintenance_mdp()
    neg = MDP(mdp.P, -np.nan_to_num(mdp.r[0]), mdp.admissible)
    a, b = mdp.solve(None), neg.solve(None)
    np.testing.assert_array_equal(a.policy.steps, b.policy.steps)
    np.testing.assert_allclose(a.g, -b.g)
    np.testing.assert_allclose(a.V, -b.V)
    assert np.all(a.g > 0)                                       # average cost per step


def test_value_iteration_is_epsilon_optimal():
    for mdp, t0 in ((MDP(*random_mdp_arrays(8, 3, 8)), 0), (periodic_model(seed=35), 1)):
        exact = mdp.solve(None, t0=t0)
        for eps in (1e-2, 1e-8):
            vi = mdp.solve(None, t0=t0, method="value_iteration", epsilon=eps)
            assert np.all(vi.g >= exact.g - eps)
            g, h = mdp.evaluate(vi.policy, None, 1.0, t0=t0)          # g and V belong to vi.policy
            np.testing.assert_allclose(vi.g, g)
            np.testing.assert_allclose(vi.V, h)
        np.testing.assert_array_equal(vi.policy.steps, exact.policy.steps)


def test_value_iteration_warns_when_optimal_gain_is_not_constant():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sol = multichain_mdp().solve(None, method="value_iteration", max_iter=200)
    assert any(issubclass(w.category, ConvergenceWarning) for w in caught)
    assert sol.iterations == 200


def test_discounted_results_have_no_gain():
    mdp = maintenance_mdp()
    assert mdp.solve(None, 0.9).g is None
    assert mdp.solve(None, 0.9, method="value_iteration").g is None
    assert mdp.solve(5, 1.0).g is None
