"""Tests for the infinite-horizon discounted solve and evaluation in maintkit.mdp.

Independent checks: policy iteration against value iteration, the Bellman
equations, a linear program (scipy.optimize.linprog), the stationary embedding
on (state, phase) pairs, long finite horizons, a model with a closed-form
answer, and reference values for pymdptoolbox's ``forest`` example. Some tests
pin the algorithms to specific equations of the notes.
"""
import warnings

import numpy as np
import pytest
from scipy.optimize import linprog

from maintkit.inference import ConvergenceWarning
from maintkit.mdp import MDP
from maintkit.time_indexed import TimeIndexed
from tests.test_mdp import maintenance_mdp, random_mdp_arrays


def periodic_model(S=4, A=3, N=3, seed=20):
    Ps, rs = zip(*(random_mdp_arrays(S, A, seed + tau) for tau in range(N)))
    return MDP(TimeIndexed.periodic(Ps), TimeIndexed.periodic(rs))


def stationary_embedding(mdp, t0=0):
    """The stationary MDP on (s, tau) equivalent to a periodic ``mdp`` (notes, Remark "Stationary embedding").

    State (s, tau) has index tau * S + s, and
    P~((s', tau+1) | (s, tau), a) = P_tau(s'|s, a), r~((s, tau), a) = r_tau(s, a).
    """
    S, A, N = mdp.n_states, mdp.n_actions, mdp.period
    P = np.zeros((S * N, A, S * N))
    r = np.zeros((S * N, A))
    adm = np.zeros((S * N, A), dtype=bool)
    for tau in range(N):
        nxt = (tau + 1) % N
        here, there = slice(tau * S, (tau + 1) * S), slice(nxt * S, (nxt + 1) * S)
        P[here, :, there] = mdp.P[t0 + tau]
        r[here] = np.nan_to_num(mdp.r[t0 + tau])
        adm[here] = mdp.admissible[t0 + tau]
    P[P.sum(axis=2) == 0, 0] = 1.0        # inadmissible rows may be all-zero: give them any valid row
    return MDP(P, r, adm, sense=mdp.sense)


def lp_values(P, r, gamma):
    """V^* of a stationary reward-maximising MDP by linear programming.

    minimise sum_s V(s)  s.t.  V(s) >= r(s, a) + gamma sum_s' P(s'|s, a) V(s')  for all s, a.
    """
    S, A, _ = P.shape
    rows, rhs = [], []
    for s in range(S):
        for a in range(A):
            row = gamma * P[s, a].copy()
            row[s] -= 1.0                  # -(V(s) - gamma P V) <= -r(s, a)
            rows.append(row)
            rhs.append(-r[s, a])
    res = linprog(np.ones(S), A_ub=np.array(rows), b_ub=np.array(rhs),
                  bounds=[(None, None)] * S, method="highs")
    assert res.success
    return res.x


def forest(S, r1=4.0, r2=2.0, p=0.1):
    """pymdptoolbox's forest management example (rewards).

    Action 0 = wait, 1 = cut. Fire (probability p) returns the forest to
    state 0; waiting otherwise ages it, the oldest state staying put.
    """
    P = np.zeros((S, 2, S))
    P[:, 0, 0] = p
    for s in range(S - 1):
        P[s, 0, s + 1] = 1 - p
    P[S - 1, 0, S - 1] = 1 - p
    P[:, 1, 0] = 1.0
    r = np.zeros((S, 2))
    r[S - 1, 0] = r1
    r[1:, 1] = 1.0
    r[S - 1, 1] = r2
    return P, r


# ---- stationary models -----------------------------------------------------

@pytest.mark.parametrize("seed, gamma", [(0, 0.9), (1, 0.95), (2, 0.5), (3, 0.99)])
def test_policy_iteration_matches_value_iteration(seed, gamma):
    mdp = MDP(*random_mdp_arrays(6, 3, seed))
    pi = mdp.solve(None, gamma)
    vi = mdp.solve(None, gamma, method="value_iteration", epsilon=1e-9)
    np.testing.assert_allclose(vi.V, pi.V, rtol=0, atol=1e-9 / 2)    # VI: within epsilon/2 of V^*
    np.testing.assert_array_equal(pi.policy.steps, vi.policy.steps)
    assert pi.policy.is_constant and pi.V.shape == (1, 6)


@pytest.mark.parametrize("seed", [4, 5, 6])
def test_matches_linear_program(seed):
    P, r = random_mdp_arrays(5, 3, seed)
    sol = MDP(P, r).solve(None, 0.9)
    np.testing.assert_allclose(sol.V[0], lp_values(P, r, 0.9), rtol=1e-8)


def test_bellman_optimality_equation_holds():
    # eq:disc_opt_stat: V^*(s) = max_a { r(s,a) + gamma sum_s' P(s'|s,a) V^*(s') }
    P, r = random_mdp_arrays(5, 3, 7)
    sol = MDP(P, r).solve(None, 0.9)
    V = sol.V[0]
    np.testing.assert_allclose(V, (r + 0.9 * P @ V).max(axis=1), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(sol.Q[0].max(axis=1), V)


def test_value_iteration_epsilon_guarantees():
    # Notes, Thm 6.3.1 of Puterman: |V^{n+1} - V^*| < eps/2 and pi_eps is eps-optimal.
    mdp = MDP(*random_mdp_arrays(8, 3, 13))
    eps = 1e-2
    exact = mdp.solve(None, 0.95).V
    vi = mdp.solve(None, 0.95, method="value_iteration", epsilon=eps)
    assert np.max(np.abs(vi.V - exact)) < eps / 2
    assert np.max(np.abs(mdp.evaluate(vi.policy, None, 0.95) - exact)) < eps


def test_value_iteration_stopping_rule():
    # Stops at the first n with max|V^{n+1} - V^n| < eps (1 - gamma) / (2 gamma) (eq:vi_stat_stop).
    P, r = random_mdp_arrays(5, 2, 14)
    mdp = MDP(P, r)
    eps, gamma = 1e-3, 0.9
    sol = mdp.solve(None, gamma, method="value_iteration", epsilon=eps)
    V, n = np.zeros(5), 0
    while True:
        n += 1
        V_new = (r + gamma * P @ V).max(axis=1)
        done = np.max(np.abs(V_new - V)) < eps * (1 - gamma) / (2 * gamma)
        V = V_new
        if done:
            break
    assert sol.iterations == n
    np.testing.assert_allclose(sol.V[0], V, rtol=1e-14)


def test_iteration_counts_reported():
    mdp = MDP(*random_mdp_arrays(6, 3, 8))
    pi = mdp.solve(None, 0.9)
    vi = mdp.solve(None, 0.9, method="value_iteration")
    assert 1 <= pi.iterations < 20
    assert vi.iterations > pi.iterations
    assert mdp.solve(5).iterations is None


def test_corridor_needs_several_improvements():
    # A cost model. States 0..10 = distance to a goal (0, absorbing, free).
    # "Forward" costs 1 and moves one step closer; "idle" costs 0.5 and stays
    # put. Idling forever costs 0.5/(1-g) = 5; walking from distance m costs
    # (1-g^m)/(1-g). So V(m) = min(10(1 - 0.9^m), 5): walk from m <= 6.
    # The myopic start (idle everywhere) is wrong near the goal, and each
    # policy-iteration step fixes only one more state.
    n, g = 10, 0.9
    P = np.zeros((n + 1, 2, n + 1))
    P[0, 0, 0] = 1.0
    P[np.arange(1, n + 1), 0, np.arange(n)] = 1.0        # forward
    P[:, 1, :] = np.eye(n + 1)                           # idle
    c = np.column_stack([np.r_[0.0, np.ones(n)], np.r_[0.0, 0.5 * np.ones(n)]])
    m = np.arange(n + 1)
    expected = np.minimum(10 * (1 - g ** m), 5.0)
    mdp = MDP(P, c, sense="min")
    for method in ("policy_iteration", "value_iteration"):
        sol = mdp.solve(None, g, method=method, epsilon=1e-10)
        np.testing.assert_allclose(sol.V[0], expected, rtol=1e-9, atol=1e-10)
        np.testing.assert_array_equal(sol.policy[0][1:], np.where(m[1:] <= 6, 0, 1))
    assert mdp.solve(None, g).iterations >= 6


@pytest.mark.parametrize("S, gamma, expected", [
    (3, 0.9, [26.244000000000014, 29.484000000000016, 33.484000000000016]),
    (6, 0.95, [36.55279246275, 38.69038266525, 41.190488165249995,
               44.11458816524999, 47.53458816524999, 51.53458816524999]),
])
def test_forest_matches_pymdptoolbox(S, gamma, expected):
    # Reference values from pymdptoolbox 4.0b3, PolicyIteration on
    # mdptoolbox.example.forest(S), which gives policy "wait" everywhere.
    sol = MDP(*forest(S)).solve(None, gamma)
    np.testing.assert_allclose(sol.V[0], expected, rtol=1e-12)
    np.testing.assert_array_equal(sol.policy[0], 0)


def test_minimising_costs_is_maximising_negated_rewards():
    P, c = random_mdp_arrays(4, 3, 9)
    for method in ("policy_iteration", "value_iteration"):
        lo = MDP(P, c, sense="min").solve(None, 0.9, method=method)
        hi = MDP(P, -c).solve(None, 0.9, method=method)
        np.testing.assert_allclose(hi.V, -lo.V)
        np.testing.assert_array_equal(hi.policy.steps, lo.policy.steps)


def test_long_finite_horizon_converges_to_infinite():
    P, r = random_mdp_arrays(5, 3, 10)
    mdp = MDP(P, r)
    inf_sol = mdp.solve(None, 0.9)
    fin = mdp.solve(300, 0.9)
    bound = 0.9 ** 300 * np.abs(r).max() / (1 - 0.9)
    np.testing.assert_allclose(fin.V[0], inf_sol.V[0], atol=bound + 1e-12)
    np.testing.assert_array_equal(fin.policy[0], inf_sol.policy[0])


def test_policy_iteration_keeps_current_action_on_ties():
    # Notes, step 3: A^{pi^{n+1}}(s) = A^{pi^n}(s) whenever it attains the maximum.
    P = np.stack([np.eye(2)] * 3, axis=1)                # every action stays put
    r = np.array([[0.5, 0.5, 0.5], [2.0, 2.0, 1.0]])
    mdp = MDP(P, r)
    np.testing.assert_array_equal(mdp.solve(None, 0.9).policy[0], [0, 0])      # myopic start
    kept = mdp.solve(None, 0.9, initial_policy=np.array([2, 1]))
    np.testing.assert_array_equal(kept.policy[0], [2, 1])
    assert kept.iterations == 1
    np.testing.assert_array_equal(
        mdp.solve(None, 0.9, initial_policy=np.array([2, 2])).policy[0], [2, 0])


def test_initial_policy_checks():
    mdp = maintenance_mdp()
    with pytest.raises(ValueError, match="not admissible"):
        mdp.solve(None, 0.9, initial_policy=np.array([1, 0, 0, 0]))
    with pytest.raises(ValueError, match="infinite horizon only"):
        mdp.solve(5, 0.9, initial_policy=np.array([0, 0, 0, 0]))
    P, r = random_mdp_arrays(3, 2, 15)
    two_phase = MDP(TimeIndexed.periodic([P, P]), r)
    with pytest.raises(ValueError, match="period dividing"):
        two_phase.solve(None, 0.9, initial_policy=TimeIndexed.periodic([np.zeros(3, int)] * 3))


def test_admissibility_respected():
    mdp = maintenance_mdp()
    sol = mdp.solve(None, 0.95)
    assert sol.policy[0][0] == 0                          # never replace a new unit
    assert sol.Q[0, 0, 1] == np.inf                       # cost model: inadmissible = +inf
    # the finite-horizon rule far from the end is the stationary optimum
    np.testing.assert_array_equal(mdp.solve(200, 0.95).policy[0], sol.policy[0])


# ---- periodic models -------------------------------------------------------

@pytest.mark.parametrize("t0", [0, 1, 5])
def test_periodic_matches_stationary_embedding(t0):
    mdp = periodic_model()
    sol = mdp.solve(None, 0.9, t0=t0)
    emb = stationary_embedding(mdp, t0).solve(None, 0.9)
    S, N = mdp.n_states, mdp.period
    np.testing.assert_allclose(sol.V, emb.V[0].reshape(N, S), rtol=1e-10)
    np.testing.assert_array_equal(sol.policy.window(0, N), emb.policy[0].reshape(N, S))
    assert sol.policy.period == N and sol.V.shape == (N, S)


def test_periodic_value_iteration_matches_policy_iteration():
    mdp = periodic_model(seed=30)
    pi = mdp.solve(None, 0.95, t0=2)
    vi = mdp.solve(None, 0.95, t0=2, method="value_iteration", epsilon=1e-9)
    np.testing.assert_allclose(vi.V, pi.V, rtol=0, atol=1e-9 / 2)
    np.testing.assert_array_equal(pi.policy.steps, vi.policy.steps)


def test_periodic_value_iteration_is_the_synchronous_update():
    # eq:vi_per_update: V^{n+1}_tau = max_a { r_tau + gamma P_tau V^n_{tau+1} },
    # every phase using the *previous* iterate of the next phase.
    mdp = periodic_model(seed=35)
    N, gamma = mdp.period, 0.9
    P = [mdp.P[tau] for tau in range(N)]
    r = [mdp.r[tau] for tau in range(N)]
    V1 = np.array([r[tau].max(axis=1) for tau in range(N)])               # from V^0 = 0
    V2 = np.array([(r[tau] + gamma * P[tau] @ V1[(tau + 1) % N]).max(axis=1) for tau in range(N)])
    for n, expected in ((1, V1), (2, V2)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            sol = mdp.solve(None, gamma, method="value_iteration", max_iter=n)
        np.testing.assert_allclose(sol.V, expected, rtol=1e-14)


def test_periodic_bellman_optimality_equation():
    # eq:disc_opt_per
    mdp = periodic_model(seed=40)
    sol = mdp.solve(None, 0.9, t0=1)
    N = mdp.period
    for tau in range(N):
        P, r = mdp.P[1 + tau], mdp.r[1 + tau]
        np.testing.assert_allclose(sol.V[tau], (r + 0.9 * P @ sol.V[(tau + 1) % N]).max(axis=1),
                                   rtol=1e-12)


def test_periodic_long_finite_horizon_converges():
    mdp = periodic_model(seed=50)
    inf_sol = mdp.solve(None, 0.9, t0=2)
    fin = mdp.solve(300, 0.9, t0=2)
    for k in range(6):                                   # two full periods
        np.testing.assert_allclose(fin.V[k], inf_sol.V[k % 3], atol=1e-10)
        np.testing.assert_array_equal(fin.policy[k], inf_sol.policy[k])


def test_seasonal_demo_model_solves():
    import importlib.util
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / "examples" / "mdp_finite_horizon_demo.py"
    spec = importlib.util.spec_from_file_location("demo", path)
    demo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(demo)
    mdp = demo.build_model()
    sol = mdp.solve(None, 0.99, t0=6)
    assert sol.policy.period == 12
    emb = stationary_embedding(mdp, 6).solve(None, 0.99)
    np.testing.assert_allclose(sol.V, emb.V[0].reshape(12, 5), rtol=1e-9)


# ---- evaluate --------------------------------------------------------------

def test_evaluate_optimal_policy_reproduces_values():
    mdp = periodic_model(seed=60)
    sol = mdp.solve(None, 0.9, t0=1)
    np.testing.assert_allclose(mdp.evaluate(sol.policy, None, 0.9, t0=1), sol.V)


def test_evaluate_periodic_matches_vector_formula():
    # eq:disc_eval_per_vec for every tau, not only tau = 0:
    # V_tau = (I - g^N Phi_{tau,N})^{-1} sum_j g^j Phi_{tau,j} r_{tau+j}
    mdp = periodic_model(seed=65)
    N, S, g = mdp.period, mdp.n_states, 0.9
    A_pi = TimeIndexed.periodic([np.array([0, 1, 2, 0]), np.array([2, 2, 1, 0]), np.array([1, 0, 0, 2])])
    s = np.arange(S)
    P_pi = [mdp.P[tau][s, A_pi[tau]] for tau in range(N)]
    r_pi = [mdp.r[tau][s, A_pi[tau]] for tau in range(N)]
    V = mdp.evaluate(A_pi, None, g)
    for tau in range(N):
        Phi, rhs = np.eye(S), np.zeros(S)
        for j in range(N):
            rhs += g ** j * Phi @ r_pi[(tau + j) % N]
            Phi = Phi @ P_pi[(tau + j) % N]
        np.testing.assert_allclose(V[tau], np.linalg.solve(np.eye(S) - g ** N * Phi, rhs), rtol=1e-12)


def test_evaluate_suboptimal_policy_is_worse():
    P, r = random_mdp_arrays(5, 3, 11)
    mdp = MDP(P, r)
    best = mdp.solve(None, 0.9).V[0]
    rng = np.random.default_rng(0)
    for _ in range(5):
        A_pi = rng.integers(0, 3, size=5)
        assert np.all(mdp.evaluate(A_pi, None, 0.9)[0] <= best + 1e-12)


def test_evaluate_policy_with_its_own_period():
    # Model period 2, policy period 3: the cycle is 6 steps long.
    P0, r0 = random_mdp_arrays(3, 2, 70)
    P1, r1 = random_mdp_arrays(3, 2, 71)
    mdp = MDP(TimeIndexed.periodic([P0, P1]), TimeIndexed.periodic([r0, r1]))
    policy = TimeIndexed.periodic([np.array([0, 1, 0]), np.array([1, 1, 0]), np.array([0, 0, 1])])
    V = mdp.evaluate(policy, None, 0.9, t0=1)
    assert V.shape == (6, 3)
    long = mdp.evaluate(policy, 400, 0.9, t0=1)
    np.testing.assert_allclose(long[:6], V, atol=1e-10)


def test_evaluate_matches_induced_chain_analysis():
    # eq:disc_eval_stat_vec on the policy's chain: V = (I - g P^pi)^{-1} r^pi
    mdp = maintenance_mdp()
    A_pi = np.array([0, 0, 1, 1])
    P_pi = mdp.induced_chain(A_pi).transitions[0]
    r_pi = mdp.policy_rewards(A_pi)[0]
    np.testing.assert_allclose(mdp.evaluate(A_pi, None, 0.95)[0],
                               np.linalg.solve(np.eye(4) - 0.95 * P_pi, r_pi))


# ---- errors and warnings ---------------------------------------------------

def test_infinite_horizon_needs_discount_below_one():
    with pytest.raises(ValueError, match="discount < 1"):
        maintenance_mdp().solve(None)
    with pytest.raises(ValueError, match="discount < 1"):
        maintenance_mdp().evaluate(np.array([0, 0, 1, 1]), None, 1.0)


def test_infinite_horizon_needs_repeating_model():
    P, r = random_mdp_arrays(3, 2, 0)
    mdp = MDP(TimeIndexed.finite([P, P]), r)
    with pytest.raises(ValueError, match="infinite horizon"):
        mdp.solve(None, 0.9)


def test_infinite_horizon_rejects_terminal_and_finite_policy():
    mdp = maintenance_mdp()
    with pytest.raises(ValueError, match="terminal"):
        mdp.solve(None, 0.9, terminal=np.zeros(4))
    with pytest.raises(ValueError, match="finite"):
        mdp.evaluate(mdp.solve(5, 0.9).policy, None, 0.9)
    with pytest.raises(ValueError, match="not admissible"):
        mdp.evaluate(np.array([1, 0, 0, 0]), None, 0.9)


def test_method_and_argument_validation():
    mdp = maintenance_mdp()
    with pytest.raises(ValueError, match="method must be"):
        mdp.solve(None, 0.9, method="simplex")
    with pytest.raises(ValueError, match="infinite horizon only"):
        mdp.solve(5, 0.9, method="value_iteration")
    with pytest.raises(ValueError, match="epsilon"):
        mdp.solve(None, 0.9, method="value_iteration", epsilon=0.0)
    with pytest.raises(ValueError, match="max_iter"):
        mdp.solve(None, 0.9, max_iter=0)


def test_convergence_warnings_when_capped():
    mdp = MDP(*random_mdp_arrays(4, 2, 12))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sol = mdp.solve(None, 0.99, method="value_iteration", max_iter=3)
    assert any(issubclass(w.category, ConvergenceWarning) for w in caught)
    assert sol.iterations == 3

    P = np.zeros((11, 2, 11))                             # the corridor needs >= 6 PI steps
    P[0, 0, 0] = 1.0
    P[np.arange(1, 11), 0, np.arange(10)] = 1.0
    P[:, 1, :] = np.eye(11)
    c = np.column_stack([np.r_[0.0, np.ones(10)], np.r_[0.0, 0.5 * np.ones(10)]])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sol = MDP(P, c, sense="min").solve(None, 0.9, max_iter=2)
    assert any(issubclass(w.category, ConvergenceWarning) for w in caught)
    # V is still the exact value of the policy returned
    np.testing.assert_allclose(sol.V, MDP(P, c, sense="min").evaluate(sol.policy, None, 0.9))
