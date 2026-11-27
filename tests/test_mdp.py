"""Tests for maintkit.mdp: model construction, finite-horizon solve, evaluation, induced chains."""
import itertools

import numpy as np
import pytest

from maintkit.mdp import MDP
from maintkit.time_indexed import TimeIndexed


def random_mdp_arrays(S, A, seed, zero_frac=0.3):
    """Random P (S, A, S) and rewards r (S, A)."""
    rng = np.random.default_rng(seed)
    P = rng.random((S, A, S)) * (rng.random((S, A, S)) > zero_frac)
    P[np.arange(S), :, np.arange(S)] += 0.05            # no all-zero rows
    P /= P.sum(axis=2, keepdims=True)
    r = rng.random((S, A)) * 10
    return P, r


def maintenance_mdp(cost_replace=5.0, cost_fail=50.0):
    """A cost model (sense="min"): states 0 (new) .. 3 (failed); actions 0 = continue, 1 = replace.

    Continue degrades stochastically and costs cost_fail if in the failed
    state; replace returns to new. Replace is not admissible in state 0.
    """
    cont = np.array([
        [0.7, 0.3, 0.0, 0.0],
        [0.0, 0.6, 0.3, 0.1],
        [0.0, 0.0, 0.5, 0.5],
        [0.0, 0.0, 0.0, 1.0],
    ])
    replace = np.zeros((4, 4))
    replace[1:, 0] = 1.0                                # row 0 left as zeros: inadmissible
    P = np.stack([cont, replace], axis=1)               # P[s, a, s']
    c = np.array([[0.0, np.nan], [0.0, cost_replace], [0.0, cost_replace],
                  [cost_fail, cost_replace + 10.0]])
    admissible = np.array([[True, False], [True, True], [True, True], [True, True]])
    return MDP(P, c, admissible, sense="min", states=["new", "worn", "bad", "failed"],
               actions=["continue", "replace"])


def brute_force(mdp, horizon, discount, terminal, t0=0):
    """Best value per initial state over every deterministic Markov policy."""
    S, A = mdp.n_states, mdp.n_actions
    better = np.maximum if mdp.sense == "max" else np.minimum
    best = np.full(S, -np.inf if mdp.sense == "max" else np.inf)
    for flat in itertools.product(range(A), repeat=S * horizon):
        A_pi = np.array(flat).reshape(horizon, S)
        try:
            V = mdp.evaluate(TimeIndexed.finite(A_pi), horizon, discount, terminal, t0)
        except ValueError:                              # inadmissible somewhere
            continue
        best = better(best, V[0])
    return best


# ---- construction ----------------------------------------------------------

def test_basic_properties():
    P, r = random_mdp_arrays(3, 2, 0)
    mdp = MDP(P, r)
    assert (mdp.n_states, mdp.n_actions) == (3, 2)
    assert mdp.period == 1 and mdp.length is None
    assert mdp.states == (0, 1, 2) and mdp.actions == (0, 1)
    assert mdp.sense == "max"


def test_joint_period_and_length():
    P, r = random_mdp_arrays(3, 2, 0)
    P2, r2 = random_mdp_arrays(3, 2, 1)
    assert MDP(TimeIndexed.periodic([P, P2]), TimeIndexed.periodic([r, r2, r])).period == 6
    assert MDP(TimeIndexed.periodic([P, P2]), TimeIndexed.finite([r] * 5)).length == 5


def test_unwrapped_stack_refused():
    P, r = random_mdp_arrays(3, 2, 0)
    with pytest.raises(TypeError, match="periodic.*finite"):
        MDP(np.stack([P, P]), r)


def test_bad_row_names_state_action_and_step():
    P, r = random_mdp_arrays(3, 2, 0)
    bad = P.copy()
    bad[2, 1, 0] += 0.2
    with pytest.raises(ValueError, match="state 2, action 1 at step 1"):
        MDP(TimeIndexed.periodic([P, bad]), r)


def test_shape_mismatches():
    P, r = random_mdp_arrays(3, 2, 0)
    with pytest.raises(ValueError, match="r must have shape"):
        MDP(P, r.T)
    with pytest.raises(ValueError, match=r"\(S, A, S\)"):
        MDP(np.ones((3, 2, 4)) / 4, r)
    with pytest.raises(ValueError, match="admissible must have shape"):
        MDP(P, r, np.ones((2, 3), dtype=bool))


def test_admissible_must_be_boolean_and_leave_an_action():
    P, r = random_mdp_arrays(3, 2, 0)
    with pytest.raises(TypeError, match="boolean"):
        MDP(P, r, np.ones((3, 2)))
    mask = np.ones((3, 2), dtype=bool)
    mask[1] = False
    with pytest.raises(ValueError, match="state 1 has no admissible action"):
        MDP(P, r, mask)


def test_inadmissible_rows_and_rewards_are_not_validated():
    mdp = maintenance_mdp()                             # zero row and nan cost for replace in "new"
    assert mdp.n_states == 4


def test_non_finite_reward_on_admissible_pair_refused():
    P, r = random_mdp_arrays(3, 2, 0)
    r[0, 1] = np.inf
    with pytest.raises(ValueError, match="not finite"):
        MDP(P, r)


def test_per_transition_rewards_reduce_to_expected():
    P, _ = random_mdp_arrays(3, 2, 4)
    r3 = np.random.default_rng(9).random((3, 2, 3))
    r3[P == 0] = np.nan                                 # impossible transitions may be undefined
    mdp = MDP(P, r3)
    np.testing.assert_allclose(mdp.r[0], np.nansum(P * r3, axis=2))   # sum_s' P(s'|s,a) r(s,a,s')


def test_sense_validated():
    P, r = random_mdp_arrays(3, 2, 0)
    with pytest.raises(ValueError, match="sense"):
        MDP(P, r, sense="minimise")


# ---- solve -----------------------------------------------------------------

@pytest.mark.parametrize("seed, discount", [(0, 1.0), (1, 0.9), (2, 0.5)])
def test_solve_matches_brute_force_constant(seed, discount):
    P, r = random_mdp_arrays(3, 2, seed)
    mdp = MDP(P, r)
    r_T = np.array([1.0, -2.0, 4.0])
    sol = mdp.solve(3, discount, r_T)
    np.testing.assert_allclose(sol.V[0], brute_force(mdp, 3, discount, r_T))


@pytest.mark.parametrize("t0", [0, 1, 2])
def test_solve_matches_brute_force_periodic(t0):
    P0, r0 = random_mdp_arrays(3, 2, 10)
    P1, r1 = random_mdp_arrays(3, 2, 11)
    mdp = MDP(TimeIndexed.periodic([P0, P1]), TimeIndexed.periodic([r0, r1, r0 + 1]))
    sol = mdp.solve(3, 0.95, t0=t0)
    np.testing.assert_allclose(sol.V[0], brute_force(mdp, 3, 0.95, None, t0))


def test_solve_with_admissibility_matches_brute_force():
    mdp = maintenance_mdp()
    sol = mdp.solve(3, 1.0)
    np.testing.assert_allclose(sol.V[0], brute_force(mdp, 3, 1.0, None))
    assert np.all(sol.policy.window(0, 3)[:, 0] == 0)   # never "replace" a new unit


def test_evaluating_optimal_policy_reproduces_values():
    P, r = random_mdp_arrays(4, 3, 5)
    mdp = MDP(TimeIndexed.periodic([P, P[::-1]]), r)
    sol = mdp.solve(6, 0.9, np.arange(4.0), t0=1)
    np.testing.assert_allclose(mdp.evaluate(sol.policy, 6, 0.9, np.arange(4.0), t0=1), sol.V)


def test_q_consistent_with_values_and_policy():
    P, r = random_mdp_arrays(4, 3, 12)
    sol = MDP(P, r).solve(5, 0.9)
    assert sol.Q.shape == (5, 4, 3)
    np.testing.assert_allclose(sol.Q.max(axis=2), sol.V[:5])
    chosen = np.take_along_axis(sol.Q, sol.policy.steps[..., None], axis=2)[..., 0]
    np.testing.assert_allclose(chosen, sol.V[:5])


def test_cost_model_q_marks_inadmissible_as_plus_inf():
    sol = maintenance_mdp().solve(5)
    np.testing.assert_allclose(sol.Q.min(axis=2), sol.V[:5])
    assert np.all(sol.Q[:, 0, 1] == np.inf)


def test_minimising_costs_is_maximising_negated_rewards():
    P, c = random_mdp_arrays(3, 2, 6)
    lo = MDP(P, c, sense="min").solve(4, 0.9, np.ones(3))
    hi = MDP(P, -c).solve(4, 0.9, -np.ones(3))
    np.testing.assert_allclose(hi.V, -lo.V)
    np.testing.assert_allclose(hi.Q, -lo.Q)
    np.testing.assert_array_equal(hi.policy.steps, lo.policy.steps)


def test_zero_discount_is_myopic():
    P, r = random_mdp_arrays(3, 2, 7)
    sol = MDP(P, r).solve(2, discount=0.0)
    np.testing.assert_allclose(sol.V[0], r.max(axis=1))


def test_zero_horizon_returns_terminal():
    P, r = random_mdp_arrays(3, 2, 0)
    sol = MDP(P, r).solve(0, terminal=[1.0, 2.0, 3.0])
    np.testing.assert_array_equal(sol.V, [[1.0, 2.0, 3.0]])
    assert sol.policy is None


def test_ties_go_to_lowest_action():
    P = np.stack([np.eye(2), np.eye(2)], axis=1)        # both actions stay put
    sol = MDP(P, np.zeros((2, 2))).solve(3)
    np.testing.assert_array_equal(sol.policy.steps, 0)


def test_solve_horizon_checks():
    P, r = random_mdp_arrays(3, 2, 0)
    mdp = MDP(TimeIndexed.finite([P, P, P]), r)
    assert mdp.solve(2, t0=1).horizon == 2
    with pytest.raises(ValueError, match="only defined for t < 3"):
        mdp.solve(3, t0=1)
    with pytest.raises(ValueError, match="discount < 1"):
        MDP(P, r).solve(None)
    with pytest.raises(ValueError, match="discount"):
        MDP(P, r).solve(2, discount=1.5)


def test_solution_policy_is_finite_time_indexed():
    sol = maintenance_mdp().solve(4)
    assert sol.policy.length == 4 and sol.policy.shape == (4,)
    assert sol.policy.dtype.kind == "i"


def test_maintenance_policy_is_a_control_limit():
    # Long horizon, so the first decision function is close to stationary:
    # once replacement is worth it, it stays worth it in every worse state.
    A_0 = maintenance_mdp().solve(50, 0.95).policy[0]
    assert A_0[0] == 0
    switch = np.argmax(A_0 == 1)
    assert switch > 0 and np.all(A_0[switch:] == 1)


# ---- evaluate, policies ------------------------------------------------------

def test_evaluate_stationary_policy_from_plain_array():
    P, r = random_mdp_arrays(3, 2, 8)
    mdp = MDP(P, r)
    A_pi = np.array([1, 0, 1])
    V = mdp.evaluate(A_pi, 2, 0.9)
    s = np.arange(3)
    P_pi, r_pi = P[s, A_pi], r[s, A_pi]
    np.testing.assert_allclose(V[0], r_pi + 0.9 * P_pi @ r_pi)


def test_evaluate_rejects_bad_policies():
    mdp = maintenance_mdp()
    with pytest.raises(ValueError, match="not admissible"):
        mdp.evaluate(np.array([1, 0, 0, 0]), 2)
    with pytest.raises(ValueError, match="action indices"):
        mdp.evaluate(np.array([0, 0, 0, 2]), 2)
    with pytest.raises(TypeError, match="integer"):
        mdp.evaluate(np.zeros(4), 2)
    with pytest.raises(ValueError, match="only defined"):
        mdp.evaluate(TimeIndexed.finite([np.zeros(4, dtype=int)] * 2), 3)


def test_policy_rewards():
    mdp = maintenance_mdp()
    r_pi = mdp.policy_rewards(np.array([0, 1, 1, 1]))
    np.testing.assert_allclose(r_pi[0], [0.0, 5.0, 5.0, 15.0])   # costs, in the user's units


# ---- induced chain ----------------------------------------------------------

def test_induced_chain_rows_come_from_chosen_actions():
    mdp = maintenance_mdp()
    A_pi = np.array([0, 0, 1, 1])
    chain = mdp.induced_chain(A_pi)
    P = mdp.P[0]
    np.testing.assert_allclose(chain.transitions[0], np.stack([P[s, a] for s, a in enumerate(A_pi)]))
    assert chain.states == mdp.states and chain.is_homogeneous


def test_induced_chain_period_combines():
    P0, r = random_mdp_arrays(3, 2, 1)
    P1, _ = random_mdp_arrays(3, 2, 2)
    mdp = MDP(TimeIndexed.periodic([P0, P1]), r)
    policy = TimeIndexed.periodic([np.array([0, 1, 0]), np.array([1, 1, 0]), np.array([0, 0, 1])])
    chain = mdp.induced_chain(policy, t0=1)
    assert chain.period == 6
    np.testing.assert_allclose(chain.transitions[0], P1[[0, 1, 2], [0, 1, 0]])   # model time 1
    finite = mdp.induced_chain(mdp.solve(4).policy)
    assert finite.length == 4


def test_induced_chain_rejects_inadmissible_policy():
    with pytest.raises(ValueError, match="not admissible"):
        maintenance_mdp().induced_chain(np.array([1, 1, 1, 1]))


def test_simulated_cost_matches_evaluation():
    mdp = maintenance_mdp()
    sol = mdp.solve(8, 1.0)
    chain = mdp.induced_chain(sol.policy)
    paths = chain.simulate("worn", 8, n_paths=20000, rng=2)
    r_pi = mdp.policy_rewards(sol.policy)
    totals = sum(r_pi[k][paths[:, k]] for k in range(8))
    se = totals.std() / np.sqrt(len(totals))
    assert abs(totals.mean() - sol.V[0, 1]) < 5 * se


def test_long_run_behaviour_of_optimal_stationary_rule():
    # The chain under the near-stationary rule is a repairable degradation
    # chain: irreducible, so availability = 1 - pi(failed) is well defined.
    mdp = maintenance_mdp()
    A_0 = mdp.solve(50, 0.95).policy[0]
    chain = mdp.induced_chain(A_0)
    assert chain.is_irreducible()
    pi = chain.stationary_distribution()
    assert abs(pi.sum() - 1) < 1e-12 and pi[3] < 0.2


# ---- distribution without the induced chain ----------------------------------

def periodic_mdp():
    P0, r = random_mdp_arrays(4, 3, 21)
    P1, _ = random_mdp_arrays(4, 3, 22)
    P2, _ = random_mdp_arrays(4, 3, 23)
    return MDP(TimeIndexed.periodic([P0, P1, P2]), r)


@pytest.mark.parametrize("t0", [0, 2])
def test_distribution_matches_induced_chain(t0):
    mdp = periodic_mdp()
    policy = mdp.solve(7, 0.9, t0=t0).policy
    pi0 = np.array([0.1, 0.2, 0.3, 0.4])
    expected = mdp.induced_chain(policy, t0=t0).distribution(pi0, 7)
    np.testing.assert_allclose(mdp.distribution(policy, pi0, 7, t0=t0), expected, rtol=1e-13)


def test_distribution_gives_the_expected_cost():
    mdp = maintenance_mdp()
    terminal = np.array([0.0, 1.0, 3.0, 20.0])
    sol = mdp.solve(6, 1.0, terminal)
    D = mdp.distribution(sol.policy, [1.0, 0.0, 0.0, 0.0], 6)
    s = np.arange(4)
    cost = sum(D[k] @ mdp.r[k][s, sol.policy[k]] for k in range(6)) + D[6] @ terminal
    assert cost == pytest.approx(sol.V[0, 0], rel=1e-12)


def test_distribution_checks_its_arguments():
    mdp = maintenance_mdp()
    policy = mdp.solve(3).policy
    pi0 = [1.0, 0.0, 0.0, 0.0]
    with pytest.raises(ValueError, match="policy"):
        mdp.distribution(policy, pi0, 4)                    # policy too short
    with pytest.raises(ValueError, match="not admissible"):
        mdp.distribution(np.array([1, 1, 1, 1]), pi0, 2)
    with pytest.raises(ValueError, match="probability vector"):
        mdp.distribution(policy, [0.5, 0.0, 0.0, 0.0], 2)
    with pytest.raises(ValueError, match="finite horizon"):
        mdp.distribution(np.array([0, 0, 0, 0]), pi0, None)
