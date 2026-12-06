"""Finite-state, finite-action Markov decision processes.

Notation follows the notes "Periodic Markov Decision Processes" (labels such as
``eq:disc_opt_per`` refer to equations there):

* ``P[s, a, s'] = P(s' | s, a)``, shape ``(S, A, S)``; ``r[s, a] = r(s, a)``,
  shape ``(S, A)``. Either may be constant, periodic or finite in time (see
  :class:`maintkit.time_indexed.TimeIndexed`); a plain array is constant.
* ``A_k(s)``, the admissible actions, is a boolean ``(S, A)`` array.
* The default is to *maximise* expected total (discounted) reward; over an
  infinite horizon with ``discount = 1``, the long-run average reward (gain)
  per step. Pass ``sense="min"`` when ``r`` holds costs: internally the costs
  are negated and every algorithm runs in the maximisation form of the notes.
* Inadmissible pairs get ``r(s, a) = -inf`` (in maximisation form), so ``max``
  and ``argmax`` never select them.
* Time: decision epoch ``k``, horizon ``T`` (``horizon`` argument, None for
  ``T = infinity``), period ``N``, phase ``tau = k mod N``, iteration ``n``,
  discount ``gamma``. ``t0`` is the model time of the first decision; results
  are indexed relative to it, so step/phase ``k`` is model time ``t0 + k``.
* A policy is a TimeIndexed of decision functions ``A_pi[k]``, each an ``(S,)``
  integer array: ``A_pi[k][s] = A^pi_k(s)``. A plain ``(S,)`` array is a
  stationary policy.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

from maintkit.inference import ConvergenceWarning
from maintkit.markov_chain import MarkovChain
from maintkit.time_indexed import TimeIndexed, _alignment, as_time_indexed, check_horizon

__all__ = ["MDP", "MDPSolution"]

# Policy iteration keeps the current action when it attains the maximum
# (notes, step 3). "Attains" is tested to this relative tolerance, so that
# rounding cannot make the iteration cycle between equally good policies.
_TIE_RTOL = 1e-10

# alpha in the aperiodicity transformation alpha I + (1 - alpha) Phi used by
# average-reward value iteration (eq:avg_vi_update).
_APERIODIC = 0.5


@dataclass(frozen=True)
class MDPSolution:
    """Result of :meth:`MDP.solve`.

    Values are in the user's units: rewards for ``sense="max"``, costs for
    ``sense="min"``.

    Finite horizon ``T``:

    * ``V`` is ``(T + 1, S)``: ``V[k]`` is the optimal value from step ``k``
      (time ``t0 + k``), and ``V[T]`` is the terminal reward ``r_T``.
    * ``policy`` is a finite TimeIndexed of ``T`` decision functions, or None
      when ``T = 0``.
    * ``Q`` is ``(T, S, A)``: ``Q[k, s, a] = r_k(s, a) + gamma * sum_s' P_k(s'|s, a) V[k+1](s')``.

    Infinite horizon (``horizon`` is None), period ``N``:

    * ``V`` is ``(N, S)``: ``V[tau]`` is the value from phase ``tau`` (time
      ``t0 + tau``). Policy iteration gives ``V^*`` exactly; value iteration
      gives its final iterate ``V^{n+1}``, within ``epsilon / 2`` of ``V^*``.
    * ``policy`` is a periodic TimeIndexed of ``N`` decision functions
      (constant when ``N = 1``).
    * ``Q`` is ``(N, S, A)``, formed with ``V[tau + 1 mod N]``.

    Average reward (``horizon`` is None, ``discount = 1``), period ``N``:

    * ``g`` is ``(N, S)``: the gain (long-run average reward per step) of
      ``policy`` from state ``s`` at phase ``tau``; it is constant when the
      model is unichain.
    * ``V`` is ``(N, S)``: the bias ``h`` of ``policy``, normalised so that
      ``P*~ h~ = 0`` on the stationary embedding. Both value and policy
      iteration return the exact ``g`` and ``h`` of the policy they return.
    * ``Q`` is ``(N, S, A)``: ``Q[tau, s, a] = r_tau(s, a) + sum_s' P_tau(s'|s, a) V[tau + 1 mod N](s')``.

    Inadmissible pairs have ``Q = -inf`` (``+inf`` for ``sense="min"``).
    """

    V: np.ndarray
    policy: TimeIndexed
    Q: np.ndarray
    horizon: int
    t0: int
    discount: float
    iterations: int = None
    g: np.ndarray = None


class MDP:
    """A Markov decision process with finitely many states and actions.

    Parameters
    ----------
    P : array_like (S, A, S) or TimeIndexed
        Transition probabilities, ``P[s, a, s'] = P(s' | s, a)``.
    r : array_like (S, A) or (S, A, S), or TimeIndexed
        Expected stage reward ``r(s, a)``, or a reward per transition
        ``r(s, a, s')``, which is converted to
        ``r(s, a) = sum_s' P(s'|s, a) r(s, a, s')``.
    admissible : array_like of bool (S, A), or TimeIndexed, optional
        ``admissible[s, a]`` is True when ``a`` is in ``A_k(s)``. Default: all
        actions everywhere. Transition rows and rewards of inadmissible pairs
        are ignored, so they may be left as zeros (or ``nan``).
    sense : {"max", "min"}
        Maximise rewards (default) or minimise costs.
    states, actions : sequence, optional
        Labels, in array order.
    atol : float
        Tolerance on transition row sums.
    """

    def __init__(self, P, r, admissible=None, *, sense="max",
                 states=None, actions=None, atol=1e-10):
        if sense not in ("max", "min"):
            raise ValueError(f"sense must be 'max' or 'min', got {sense!r}")
        self.sense = sense
        self._sign = 1.0 if sense == "max" else -1.0     # maximisation form: sign * r
        self.atol = float(atol)

        P = as_time_indexed(P, 3, name="P")
        S, A, S2 = P.shape
        if S != S2:
            raise ValueError(f"P must have shape (S, A, S), got steps of shape {P.shape}")
        if S == 0 or A == 0:
            raise ValueError("an MDP needs at least one state and one action")
        if not np.all(np.isfinite(P.steps)) or np.any(P.steps < -self.atol):
            raise ValueError("transition probabilities must be finite and non-negative")
        self.P = TimeIndexed(np.clip(P.steps.astype(float), 0.0, None), repeat=P.repeat)

        self.r = self._expected_rewards(r, S, A)

        if admissible is None:
            admissible = np.ones((S, A), dtype=bool)
        adm = as_time_indexed(admissible, 2, name="admissible")
        if adm.shape != (S, A):
            raise ValueError(f"admissible must have shape {(S, A)}, got {adm.shape}")
        if adm.dtype != bool:
            raise TypeError(f"admissible must be boolean, got dtype {adm.dtype}")
        self.admissible = adm

        self._validate()
        self.states = self._labels(states, S, "state")
        self.actions = self._labels(actions, A, "action")

    # ---- construction helpers -----------------------------------------------

    def _expected_rewards(self, r, S, A):
        ndim = len(r.shape) if isinstance(r, TimeIndexed) else np.ndim(r)
        if ndim == 2:
            r = as_time_indexed(r, 2, name="r")
            if r.shape != (S, A):
                raise ValueError(f"r must have shape {(S, A)}, got {r.shape}")
            return TimeIndexed(r.steps.astype(float), repeat=r.repeat)
        if ndim == 3:
            r = as_time_indexed(r, 3, name="r")
            if r.shape != (S, A, S):
                raise ValueError(f"per-transition rewards must have shape {(S, A, S)}, got {r.shape}")

            # r(s, a) = sum_s' P(s'|s, a) r(s, a, s'). Impossible transitions
            # contribute nothing, even if their reward is inf or nan.
            def expected(P_k, r_k):
                with np.errstate(invalid="ignore"):
                    return np.where(P_k > 0, P_k * r_k, 0.0).sum(axis=2)
            return TimeIndexed.map(expected, self.P, r)
        raise ValueError(f"r must be (S, A) or (S, A, S), got {ndim} dimensions")

    def _validate(self):
        """Admissible rows of P must sum to 1 with finite rewards; every state needs an action."""
        n_steps, _ = _alignment([self.P, self.r, self.admissible])
        for k in range(n_steps):
            P_k, r_k, adm_k = self.P[k], self.r[k], self.admissible[k]
            no_action = ~adm_k.any(axis=1)
            if no_action.any():
                raise ValueError(f"state {np.flatnonzero(no_action)[0]} has no admissible action at step {k}")
            row_sums = P_k.sum(axis=2)                             # (S, A)
            bad = adm_k & (np.abs(row_sums - 1.0) > self.atol)
            if bad.any():
                s, a = np.argwhere(bad)[0]
                raise ValueError(
                    f"state {s}, action {a} at step {k}: transition row sums to "
                    f"{row_sums[s, a]:.12g}, not 1 (atol={self.atol:g})"
                )
            bad = adm_k & ~np.isfinite(r_k)
            if bad.any():
                s, a = np.argwhere(bad)[0]
                raise ValueError(
                    f"reward of action {a} in state {s} at step {k} is not finite, "
                    "but the action is admissible there"
                )

    @staticmethod
    def _labels(labels, n, what):
        if labels is None:
            return tuple(range(n))
        labels = tuple(labels)
        if len(labels) != n:
            raise ValueError(f"got {len(labels)} {what} labels for {n} {what}s")
        if len(set(labels)) != n:
            raise ValueError(f"{what} labels must be unique")
        return labels

    # ---- properties ---------------------------------------------------------

    @property
    def n_states(self):
        return self.P.shape[0]

    @property
    def n_actions(self):
        return self.P.shape[1]

    @property
    def length(self):
        """Number of time steps the model is defined for, None if unbounded."""
        n_steps, repeat = _alignment([self.P, self.r, self.admissible])
        return None if repeat else n_steps

    @property
    def period(self):
        """Period ``N`` = lcm of the periods of P, r and A; None if finite."""
        n_steps, repeat = _alignment([self.P, self.r, self.admissible])
        return n_steps if repeat else None

    # ---- the model at a step, in maximisation form ---------------------------

    def _stage(self, k):
        """``P_k`` ``(S, A, S)`` and ``r_k`` ``(S, A)`` at model time ``k``.

        ``r_k`` is in maximisation form (costs negated) with ``-inf`` for
        inadmissible pairs.
        """
        r_k = np.where(self.admissible[k], self._sign * self.r[k], -np.inf)
        return self.P[k], r_k

    def _phases(self, t0, N):
        """``P`` ``(N, S, A, S)`` and ``r`` ``(N, S, A)`` for phases ``tau = 0..N-1`` (time ``t0 + tau``)."""
        P = self.P.window(t0, N)
        r = np.where(self.admissible.window(t0, N), self._sign * self.r.window(t0, N), -np.inf)
        return P, r

    # ---- argument checks ----------------------------------------------------

    def _check(self, horizon, t0):
        """Check every part of the model is defined over the horizon (None: forever)."""
        for seq, name in ((self.P, "P"), (self.r, "r"), (self.admissible, "admissible")):
            horizon, t0 = check_horizon(seq, horizon, t0, name=name)
        return horizon, t0

    def _check_infinite(self, terminal, t0):
        t0 = self._check(None, t0)[1]
        if terminal is not None:
            raise ValueError("a terminal reward has no meaning over an infinite horizon")
        return t0

    def _terminal(self, terminal):
        if terminal is None:
            return np.zeros(self.n_states)
        terminal = np.asarray(terminal, dtype=float)
        if terminal.shape != (self.n_states,):
            raise ValueError(f"terminal must have shape ({self.n_states},), got {terminal.shape}")
        if not np.all(np.isfinite(terminal)):
            raise ValueError("terminal rewards must be finite")
        return terminal

    @staticmethod
    def _discount(discount):
        gamma = float(discount)
        if not 0.0 <= gamma <= 1.0:
            raise ValueError(f"discount must be in [0, 1], got {gamma}")
        return gamma

    # ---- solving ------------------------------------------------------------

    def solve(self, horizon, discount=1.0, terminal=None, t0=0, *,
              method=None, epsilon=1e-8, initial_policy=None, max_iter=None):
        """Optimal policy over a finite or infinite horizon.

        Parameters
        ----------
        horizon : int or None
            Number of decision epochs ``T``, or None for ``T = infinity``.
        discount : float
            ``gamma`` in ``[0, 1]``. With an infinite horizon, ``gamma = 1``
            selects the average reward criterion: the policy maximises the
            gain (long-run average reward per step), and the result holds
            the gain ``g`` and bias ``h`` (see :class:`MDPSolution`).
        terminal : array_like (S,), optional
            Terminal reward ``r_T`` (cost, for ``sense="min"``). Default zero.
            Finite horizon only.
        t0 : int
            Model time of the first decision; selects the phase of a periodic model.
        method : {"policy_iteration", "value_iteration"}, optional
            Infinite horizon only; default policy iteration. A finite horizon
            is solved by backward induction.
        epsilon : float
            Value iteration: the returned policy is ``epsilon``-optimal. With
            ``gamma < 1`` the returned values are within ``epsilon / 2`` of
            ``V^*``; with ``gamma = 1`` its gain is within ``epsilon`` of the
            optimal gain.
        initial_policy : TimeIndexed or array_like, optional
            Policy iteration: the starting policy ``pi^0``, constant or with a
            period dividing ``N``. Default: the myopic policy
            ``argmax_a r_tau(s, a)``.
        max_iter : int, optional
            Cap on iterations ``n`` (default 1000 for policy iteration, 100000
            for value iteration). A :class:`~maintkit.inference.ConvergenceWarning`
            is issued if it is reached.

        Returns
        -------
        MDPSolution

        Backward induction and value iteration choose the lowest action index
        among exact ties; policy iteration keeps the current action whenever it
        attains the maximum.

        Average reward (notes, Sec. "Average reward"): policy iteration is the
        multichain algorithm, so it needs no assumption on the chain structure
        and returns a gain-optimal policy. Value iteration is relative value
        iteration over whole periods, each iteration a backward induction over
        one period, with the aperiodicity transformation
        ``alpha I + (1 - alpha) Phi`` (eq:avg_vi_update). It stops when the span
        of the per-period increment is below ``N epsilon`` (eq:avg_vi_stop). That
        span only shrinks to zero when
        the optimal gain is the same from every state (e.g. unichain or
        communicating models); otherwise value iteration stops at
        ``max_iter`` with a warning.
        """
        gamma = self._discount(discount)
        if horizon is None:
            t0 = self._check_infinite(terminal, t0)
            if method is None or method == "policy_iteration":
                return self._policy_iteration(gamma, t0, initial_policy, max_iter)
            if method == "value_iteration":
                return self._value_iteration(gamma, t0, epsilon, max_iter)
            raise ValueError(f"method must be 'policy_iteration' or 'value_iteration', got {method!r}")
        if method is not None or initial_policy is not None:
            raise ValueError("method and initial_policy apply to an infinite horizon only; "
                             "a finite horizon is solved by backward induction")
        T, t0 = self._check(horizon, t0)
        return self._backward_induction(T, gamma, self._terminal(terminal), t0)

    def _backward_induction(self, T, gamma, r_T, t0):
        """Finite horizon: the optimality equations (eq:disc_opt_tv) from k = T-1 down to 0."""
        S, A = self.n_states, self.n_actions
        V = np.empty((T + 1, S))
        Q = np.empty((T, S, A))
        A_pi = np.empty((T, S), dtype=int)
        V[T] = self._sign * r_T

        for k in range(T - 1, -1, -1):
            P_k, r_k = self._stage(t0 + k)
            Q[k] = r_k + gamma * P_k @ V[k + 1]          # Q_k(s,a) = r_k(s,a) + gamma sum_s' P_k(s'|s,a) V_{k+1}(s')
            A_pi[k] = Q[k].argmax(axis=1)
            V[k] = Q[k].max(axis=1)

        policy = TimeIndexed.finite(A_pi) if T > 0 else None
        return MDPSolution(self._sign * V, policy, self._sign * Q, T, t0, gamma)

    def _value_iteration(self, gamma, t0, epsilon, max_iter):
        """Periodic value iteration (notes, eq:vi_per_update to eq:vi_per_policy); N = 1 is stationary."""
        if epsilon <= 0:
            raise ValueError(f"epsilon must be positive, got {epsilon}")
        max_iter = 100_000 if max_iter is None else int(max_iter)
        if max_iter < 1:
            raise ValueError(f"max_iter must be at least 1, got {max_iter}")
        N, S = self.period, self.n_states

        if gamma == 1.0:
            # Average reward: relative value iteration over whole periods. L W
            # is backward induction over one period from the terminal value W.
            V = np.zeros(S)                                          # step 1: V^0 = 0, at phase 0
            for n in range(1, max_iter + 1):
                cycle = self._backward_induction(N, 1.0, self._sign * (1 - _APERIODIC) * V, t0)
                dV = _APERIODIC * V + self._sign * cycle.V[0] - V    # step 2 (eq:avg_vi_update)
                converged = dV.max() - dV.min() < N * epsilon        # step 3 (eq:avg_vi_stop)
                V = V + dV
                V -= V[0]                                            # reference state s_bar = 0
                if converged:
                    break
            else:
                warnings.warn(f"value iteration did not converge in {max_iter} iterations",
                              ConvergenceWarning, stacklevel=3)

            # pi_epsilon attains the maxima in the last backward induction, so
            # g^pi_0 > g^*_0 - epsilon. Report its exact gain and bias.
            P, r = self._phases(t0, N)
            A_pi = cycle.policy.steps
            g, h = _evaluate_periodic(*_policy_arrays(P, r, A_pi), 1.0)
            return MDPSolution(self._sign * h, TimeIndexed.periodic(A_pi),
                               self._sign * _q_values(P, r, h, 1.0), None, t0, gamma, n,
                               self._sign * g)

        P, r = self._phases(t0, N)
        stop_below = epsilon * (1 - gamma) / (2 * gamma) if gamma > 0 else np.inf

        V = np.zeros((N, S))                                       # step 1: V^0 = 0
        for n in range(1, max_iter + 1):
            V_new = _q_values(P, r, V, gamma).max(axis=2)            # step 2 (eq:vi_per_update)
            converged = np.max(np.abs(V_new - V)) < stop_below       # step 3 (eq:vi_per_stop)
            V = V_new
            if converged:
                break
        else:
            warnings.warn(f"value iteration did not converge in {max_iter} iterations",
                          ConvergenceWarning, stacklevel=3)

        Q = _q_values(P, r, V, gamma)                                # step 4 (eq:vi_per_policy)
        A_pi = Q.argmax(axis=2)
        return MDPSolution(self._sign * V, TimeIndexed.periodic(A_pi), self._sign * Q,
                           None, t0, gamma, n)

    def _policy_iteration(self, gamma, t0, initial_policy, max_iter):
        """Periodic policy iteration (notes, Sec. "Policy Iteration"); N = 1 is stationary."""
        max_iter = 1000 if max_iter is None else int(max_iter)
        if max_iter < 1:
            raise ValueError(f"max_iter must be at least 1, got {max_iter}")
        N = self.period
        P, r = self._phases(t0, N)

        if initial_policy is None:                                  # step 1: pi^0
            A_pi = r.argmax(axis=2)                                 # myopic: best immediate reward
        else:
            policy = self._policy(initial_policy)
            if policy.length is not None or N % policy.period != 0:
                raise ValueError(f"initial_policy must be constant or have a period dividing N = {N}")
            self._check_admissible(policy, N, t0)
            A_pi = policy.window(0, N)

        average = gamma == 1.0
        g = None
        if average:
            no_reward = np.where(np.isfinite(r), 0.0, -np.inf)     # Q of no_reward is P g_next

        for n in range(1, max_iter + 1):
            P_pi, r_pi = _policy_arrays(P, r, A_pi)
            if not average:
                V = _evaluate_periodic(P_pi, r_pi, gamma)           # step 2 (eq:disc_eval_per_vec)
                Q = _q_values(P, r, V, gamma)                       # step 3 (eq:pi_per_improve)
                A_new, _ = _improve(Q, A_pi)
            else:
                # Multichain policy iteration: improve the gain; only if no state
                # changes, improve the bias among the gain maximisers B^n.
                g, V = _evaluate_periodic(P_pi, r_pi, 1.0)          # step 2 (eq:avg_eval_per_vec)
                # step 3 (eq:avg_pi_stat_improve_gain)
                A_new, gain_max = _improve(_q_values(P, no_reward, g, 1.0), A_pi)
                Q = _q_values(P, r, V, 1.0)
                if np.array_equal(A_new, A_pi):                     # step 4 (eq:avg_pi_stat_improve)
                    A_new, _ = _improve(np.where(gain_max, Q, -np.inf), A_pi)

            if np.array_equal(A_new, A_pi):                         # stop: step 4 (step 5 if average)
                break
            if n == max_iter:      # stop with V and Q still belonging to A_pi
                warnings.warn(f"policy iteration did not converge in {max_iter} iterations",
                              ConvergenceWarning, stacklevel=3)
                break
            A_pi = A_new

        return MDPSolution(self._sign * V, TimeIndexed.periodic(A_pi), self._sign * Q,
                           None, t0, gamma, n, None if g is None else self._sign * g)

    # ---- policies -----------------------------------------------------------

    def _policy(self, policy):
        policy = as_time_indexed(policy, 1, name="policy")
        if policy.shape != (self.n_states,):
            raise ValueError(f"decision functions must have shape ({self.n_states},), got {policy.shape}")
        if not np.issubdtype(policy.dtype, np.integer):
            raise TypeError(f"decision functions must hold integer action indices, got dtype {policy.dtype}")
        if np.any(policy.steps < 0) or np.any(policy.steps >= self.n_actions):
            raise ValueError(f"action indices must be in 0..{self.n_actions - 1}")
        return policy

    def _check_admissible(self, policy, n_steps, t0):
        """``A^pi_k(s)`` must be in ``A_{t0+k}(s)`` for steps ``k = 0..n_steps-1``."""
        s = np.arange(self.n_states)
        for k in range(n_steps):
            A_k = policy[k]
            ok = self.admissible[t0 + k][s, A_k]
            if not ok.all():
                i = np.flatnonzero(~ok)[0]
                raise ValueError(
                    f"the policy takes action {A_k[i]} in state {i} at step {k} "
                    f"(time {t0 + k}), where it is not admissible"
                )

    def evaluate(self, policy, horizon, discount=1.0, terminal=None, t0=0):
        """Value ``V^pi`` of a given policy.

        ``policy[k]`` is the decision function at step ``k`` (time ``t0 + k``).

        Finite horizon ``T``: the evaluation equations (eq:disc_eval_tv)
        backwards from ``V[T] = r_T``. Returns ``(T + 1, S)``, laid out like
        ``MDPSolution.V``.

        Infinite horizon (``horizon=None``): the policy must be constant or
        periodic, and ``N`` is the lcm of the model's and the policy's
        periods. With ``discount < 1``, returns ``V`` ``(N, S)``, one row per
        phase, solved exactly with eq:disc_eval_per_vec. With ``discount = 1``
        (average reward), returns ``(g, h)``, the gain and bias, each
        ``(N, S)``; see :func:`_evaluate_periodic`.
        """
        gamma = self._discount(discount)
        policy = self._policy(policy)
        s = np.arange(self.n_states)

        if horizon is None:
            t0 = self._check_infinite(terminal, t0)
            if policy.length is not None:
                raise ValueError(
                    "an infinite-horizon evaluation needs a constant or periodic "
                    f"policy; this one is finite (length {policy.length})"
                )
            N, _ = _alignment([self.P.shift(t0), self.r.shift(t0),
                               self.admissible.shift(t0), policy])
            self._check_admissible(policy, N, t0)
            P, r = self._phases(t0, N)
            P_pi, r_pi = _policy_arrays(P, r, policy.window(0, N))
            if gamma < 1:
                return self._sign * _evaluate_periodic(P_pi, r_pi, gamma)
            g, h = _evaluate_periodic(P_pi, r_pi, 1.0)
            return self._sign * g, self._sign * h

        T, t0 = self._check(horizon, t0)
        check_horizon(policy, T, 0, name="policy")
        self._check_admissible(policy, T, t0)
        V = np.empty((T + 1, self.n_states))
        V[T] = self._terminal(terminal)
        for k in range(T - 1, -1, -1):
            A_k = policy[k]
            P_pi_k = self.P[t0 + k][s, A_k, :]                 # P^pi_k(s, s') = P_k(s'|s, A^pi_k(s))
            r_pi_k = self.r[t0 + k][s, A_k]                    # r^pi_k(s) = r_k(s, A^pi_k(s))
            V[k] = r_pi_k + gamma * P_pi_k @ V[k + 1]
        return V

    def induced_chain(self, policy, t0=0):
        """The Markov chain ``P^pi_k(s, s') = P_{t0+k}(s' | s, A^pi_k(s))`` of a policy.

        The chain's time 0 is the model's time ``t0``. Periods and lengths
        combine as in :meth:`TimeIndexed.map`, so a finite policy gives a
        finite chain.
        """
        policy = self._policy(policy)
        P = self.P.shift(t0)
        n_steps, _ = _alignment([P, self.admissible.shift(t0), policy])
        self._check_admissible(policy, n_steps, t0)

        s = np.arange(self.n_states)
        P_pi = lambda P_k, A_k: P_k[s, A_k, :]
        return MarkovChain(TimeIndexed.map(P_pi, P, policy), states=self.states, atol=self.atol)

    def distribution(self, policy, pi0, horizon, t0=0):
        """State distributions under ``policy`` over ``horizon`` steps from time ``t0``.

        The same as ``induced_chain(policy, t0).distribution(pi0, horizon)``,
        but ``P^pi_k`` is formed one step at a time instead of storing the
        whole induced chain, which matters for a long finite policy on a
        large state space.

        Parameters
        ----------
        policy : TimeIndexed or array_like (S,)
            ``policy[k]`` is the decision function at step ``k`` (time ``t0 + k``).
        pi0 : array_like (S,)
            Distribution of the state at time ``t0``.
        horizon : int
            Number of transitions.
        t0 : int
            Model time of the first decision.

        Returns
        -------
        ndarray (horizon + 1, S)
            Row ``k`` is the distribution of the state at step ``k``, before
            the decision taken there.
        """
        if horizon is None:
            raise ValueError("distribution needs a finite horizon")
        policy = self._policy(policy)
        horizon, t0 = self._check(horizon, t0)
        check_horizon(policy, horizon, 0, name="policy")
        self._check_admissible(policy, horizon, t0)
        pi0 = np.asarray(pi0, dtype=float)
        if pi0.shape != (self.n_states,) or np.any(pi0 < 0) or abs(pi0.sum() - 1.0) > self.atol:
            raise ValueError(f"pi0 must be a probability vector of length {self.n_states}")

        s = np.arange(self.n_states)
        out = np.empty((horizon + 1, self.n_states))
        out[0] = pi0
        for k in range(horizon):
            out[k + 1] = out[k] @ self.P[t0 + k][s, policy[k], :]    # pi_{k+1} = pi_k P^pi_k
        return out

    def policy_rewards(self, policy, t0=0):
        """TimeIndexed of ``r^pi_k(s) = r_{t0+k}(s, A^pi_k(s))`` (costs, for ``sense="min"``)."""
        policy = self._policy(policy)
        s = np.arange(self.n_states)
        r_pi = lambda r_k, A_k: r_k[s, A_k]
        return TimeIndexed.map(r_pi, self.r.shift(t0), policy)

    def __repr__(self):
        return (f"MDP(n_states={self.n_states}, n_actions={self.n_actions}, sense={self.sense!r}, "
                f"P={self.P!r})")


# ---- the equations, on arrays with a leading phase axis ---------------------

def _q_values(P, r, V, gamma):
    """``Q_tau(s, a) = r_tau(s, a) + gamma * sum_s' P_tau(s'|s, a) V_{tau+1}(s')`` for every phase.

    ``P`` is ``(N, S, A, S)``, ``r`` is ``(N, S, A)`` and ``V`` is ``(N, S)``;
    ``tau + 1`` is taken modulo ``N``.
    """
    V_next = np.roll(V, -1, axis=0)                  # V_next[tau] = V[tau + 1 mod N]
    Q = np.empty_like(r)
    for tau in range(len(r)):
        # P[tau] is (S, A, S) and V_next[tau] is (S,), so the product sums over s'
        Q[tau] = r[tau] + gamma * P[tau] @ V_next[tau]
    return Q


def _improve(Q, A_pi):
    """Greedy decision functions for ``Q`` that keep ``A_pi(s)`` wherever it attains the max.

    ``Q`` is ``(N, S, A)`` and ``A_pi`` ``(N, S)``. "Attains" is to the relative
    tolerance ``_TIE_RTOL``. Also returns the ``(N, S, A)`` mask of the actions
    that attain the max.
    """
    Q_max = Q.max(axis=2, keepdims=True)
    attains_max = Q >= Q_max - _TIE_RTOL * np.maximum(1.0, np.abs(Q_max))
    keep = np.take_along_axis(attains_max, A_pi[..., np.newaxis], axis=2)[..., 0]
    return np.where(keep, A_pi, Q.argmax(axis=2)), attains_max


def _policy_arrays(P, r, A_pi):
    """``P^pi_tau(s, s') = P_tau(s'|s, A^pi_tau(s))`` and ``r^pi_tau(s) = r_tau(s, A^pi_tau(s))``.

    ``A_pi`` is ``(N, S)``; returns ``(N, S, S)`` and ``(N, S)``.
    """
    N, S = A_pi.shape
    tau = np.arange(N)[:, np.newaxis]
    s = np.arange(S)[np.newaxis, :]
    return P[tau, s, A_pi], r[tau, s, A_pi]


def _evaluate_periodic(P_pi, r_pi, gamma):
    """Value ``V`` (``gamma < 1``), or gain and bias ``(g, h)`` (``gamma = 1``), of a periodic policy.

    Each is ``(N, S)``, one row per phase.

    Discounted (eq:disc_eval_per_vec):
    ``V_0 = (I - gamma^N Phi_{0,N})^{-1} sum_j gamma^j Phi_{0,j} r^pi_j``, then
    ``V_{N-1}, ..., V_1`` by backward substitution in eq:disc_eval_per. With
    ``N = 1`` this is ``V = (I - gamma P^pi)^{-1} r^pi`` (eq:disc_eval_stat_vec).

    Average reward (eq:avg_eval_per_vec): one period, ``Phi = Phi_{0,N}``, earns
    ``R = sum_j Phi_{0,j} r^pi_j``. With ``Phi^*`` the limiting matrix of ``Phi``
    (eq:limiting_matrix_classes),

        g_0 = Phi^* R / N,    h_0 = (I - Phi + Phi^*)^{-1} (R - N g_0),

    then ``g_{N-1}, ..., g_1`` and ``h_{N-1}, ..., h_1`` by backward
    substitution in eq:avg_eval_per. Finally ``h_tau`` is shifted by
    ``Phi_{tau,N-tau} c``, ``c = -Phi^* sum_j Phi_{0,j} h_j / N``, to make it
    the bias (eq:avg_bias_per). With ``N = 1`` this is eq:avg_pi_stat_eval,
    ``g = P^* r`` and ``h = (I - P + P^*)^{-1} (I - P^*) r``. No assumption is
    made on the chain: it may be multichain and periodic.
    """
    N, S = r_pi.shape

    # Right-hand side, accumulated backwards with matrix-vector products only:
    # r_0 + gamma P_0 (r_1 + gamma P_1 (... + gamma P_{N-2} r_{N-1}))
    rhs = r_pi[N - 1]
    for tau in range(N - 2, -1, -1):
        rhs = r_pi[tau] + gamma * P_pi[tau] @ rhs

    # Phi_{0,N} = P_0 P_1 ... P_{N-1}: N - 1 matrix products
    Phi = P_pi[0]
    for tau in range(1, N):
        Phi = Phi @ P_pi[tau]

    if gamma < 1:
        V = np.empty((N, S))
        V[0] = np.linalg.solve(np.eye(S) - gamma ** N * Phi, rhs)
        for tau in range(N - 1, 0, -1):
            V[tau] = r_pi[tau] + gamma * P_pi[tau] @ V[(tau + 1) % N]
        return V

    # Phi^* = B Pi (eq:limiting_matrix_classes): absorption probabilities @ stationary distributions
    chain = MarkovChain(Phi)
    Phi_star = chain.absorption().class_probabilities @ chain.stationary_distributions()

    g, h = np.empty((N, S)), np.empty((N, S))
    g[0] = Phi_star @ rhs / N
    h[0] = np.linalg.solve(np.eye(S) - Phi + Phi_star, rhs - N * g[0])
    for tau in range(N - 1, 0, -1):
        g[tau] = P_pi[tau] @ g[(tau + 1) % N]
        h[tau] = r_pi[tau] - g[tau] + P_pi[tau] @ h[(tau + 1) % N]

    # Bias (eq:avg_bias_per): w = sum_j Phi_{0,j} h_j, accumulated like rhs
    w = h[N - 1]
    for tau in range(N - 2, -1, -1):
        w = h[tau] + P_pi[tau] @ w
    c = -Phi_star @ w / N
    for tau in range(N - 1, -1, -1):        # c <- Phi_{tau,N-tau} c; at tau = 0, Phi c = c
        c = P_pi[tau] @ c
        h[tau] += c
    return g, h
