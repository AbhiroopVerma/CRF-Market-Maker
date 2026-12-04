"""Vanilla Counterfactual Regret Minimization (Zinkevich et al., 2007).

One iteration = one full walk of the game tree. At every infoset I we keep:

    regret_sum[a]    R^T(I, a) = sum_t  pi_{-i}(I) * ( v(I, a) - v(I) )
    strategy_sum[a]  S^T(I, a) = sum_t  pi_i(I)    * sigma^t(I, a)

and play regret matching on R. The AVERAGE strategy S / sum(S) converges to a
Nash equilibrium in two-player zero-sum games; the current strategy does not.

Reach probabilities are carried as a vector pi = [pi_0, pi_1, pi_chance]:
    * regrets are weighted by the OTHER entries (opponent x chance),
    * the average strategy is weighted by your OWN entry.
Swapping these two is one of the classic silent bugs.
"""

from __future__ import annotations

import numpy as np

from cfrmm.game import CHANCE, Game, State
from cfrmm.policy import Policy


def regret_matching(regret_sum: np.ndarray) -> np.ndarray:
    """Play each action in proportion to its positive regret; uniform if none is positive."""
    pos = np.maximum(regret_sum, 0.0)
    total = pos.sum()
    if total > 0:
        return pos / total
    return np.full(len(regret_sum), 1.0 / len(regret_sum))


class InfosetNode:
    __slots__ = ("regret_sum", "strategy_sum", "_sigma", "_sigma_iter")

    def __init__(self, n_actions: int):
        self.regret_sum = np.zeros(n_actions)
        self.strategy_sum = np.zeros(n_actions)
        self._sigma = None
        self._sigma_iter = -1

    def current_strategy(self, t: int) -> np.ndarray:
        # sigma^t is computed ONCE per iteration and frozen. Several histories map
        # to the same infoset; they must all see the same sigma^t, even though we
        # update regret_sum as we go. (Neller & Lanctot's tutorial code recomputes it
        # mid-iteration, which still converges but isn't textbook CFR.)
        if self._sigma_iter != t:
            self._sigma = regret_matching(self.regret_sum)
            self._sigma_iter = t
        return self._sigma

    def average_strategy(self) -> np.ndarray:
        total = self.strategy_sum.sum()
        if total > 0:
            return self.strategy_sum / total
        return np.full(len(self.strategy_sum), 1.0 / len(self.strategy_sum))


class CFRSolver:
    """alternating=False: one walk per iteration updates both players (simultaneous).
    alternating=True:  two walks per iteration; walk i only updates player i, and
                       player 1's walk already sees player 0's freshly updated strategy.
                       This is OpenSpiel's default and usually converges ~2x faster.
    """

    def __init__(self, game: Game, alternating: bool = False):
        self.game = game
        self.alternating = alternating
        self.nodes: dict[str, InfosetNode] = {}
        self.iteration = 0
        self._walk = 0  # stamp used to freeze sigma within one tree walk

    # ------------------------------------------------------------------ public
    def iterate(self, n: int = 1) -> None:
        for _ in range(n):
            self.iteration += 1
            updating = (0, 1) if self.alternating else ((0, 1),)
            for players in updating:
                self._walk += 1
                self._update = players if isinstance(players, tuple) else (players,)
                self._cfr(self.game.initial_state(), np.ones(3))

    def average_policy(self) -> Policy:
        return {k: node.average_strategy() for k, node in self.nodes.items()}

    def current_policy(self) -> Policy:
        return {k: regret_matching(node.regret_sum) for k, node in self.nodes.items()}

    # ---------------------------------------------------------------- the core
    def _cfr(self, s: State, pi: np.ndarray) -> np.ndarray:
        """Returns the expected utility vector (u_0, u_1) of the subtree under sigma^t."""
        if s.is_terminal():
            return np.array(s.returns())

        p = s.current_player()
        acts = s.legal_actions()

        if p == CHANCE:
            v = np.zeros(2)
            for a, prob in s.chance_outcomes():
                pi_next = pi.copy()
                pi_next[2] *= prob  # chance reach goes into slot 2
                v += prob * self._cfr(s.child(a), pi_next)
            return v

        key = s.infoset_key(p)
        node = self.nodes.get(key)
        if node is None:
            node = self.nodes[key] = InfosetNode(len(acts))
        sigma = node.current_strategy(self._walk)

        # Value of each action, and of the node under sigma.
        action_values = np.zeros((len(acts), 2))
        for i, a in enumerate(acts):
            pi_next = pi.copy()
            pi_next[p] *= sigma[i]
            action_values[i] = self._cfr(s.child(a), pi_next)
        node_value = sigma @ action_values

        if p in self._update:
            # Counterfactual reach = everyone's reach EXCEPT player p's own.
            cf_reach = np.prod(np.delete(pi, p))
            node.regret_sum += cf_reach * (action_values[:, p] - node_value[p])
            node.strategy_sum += pi[p] * sigma
        return node_value
