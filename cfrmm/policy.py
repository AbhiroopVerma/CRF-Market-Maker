"""Policies are plain dicts: infoset_key -> np.ndarray of action probabilities.

The array is aligned with state.legal_actions() at that infoset. CFR's average
strategy, the hand-coded baseline bots and (later) trained RL agents all get
exported to this one format, so a single `exploitability(game, policy)` scores
all of them.
"""

from __future__ import annotations

import numpy as np

from cfrmm.game import CHANCE, Game, State

Policy = dict[str, np.ndarray]


def action_probs(policy: Policy, state: State, player: int) -> np.ndarray:
    """Probabilities over state.legal_actions(); uniform if the infoset is missing."""
    n = len(state.legal_actions())
    p = policy.get(state.infoset_key(player))
    if p is None:
        return np.full(n, 1.0 / n)
    return p


def all_infosets(game: Game) -> dict[str, tuple[int, int]]:
    """Every decision infoset in the game -> (player, number of actions)."""
    out: dict[str, tuple[int, int]] = {}

    def walk(s: State) -> None:
        if s.is_terminal():
            return
        p = s.current_player()
        if p != CHANCE:
            out[s.infoset_key(p)] = (p, len(s.legal_actions()))
        for a in s.legal_actions():
            walk(s.child(a))

    walk(game.initial_state())
    return out


def uniform_policy(game: Game) -> Policy:
    return {k: np.full(n, 1.0 / n) for k, (_, n) in all_infosets(game).items()}
