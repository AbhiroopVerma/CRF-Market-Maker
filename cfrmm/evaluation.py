"""Exact evaluation: expected value, best response, exploitability.

Exploitability is the yardstick for EVERYTHING in this project, so this file has
to be right. All functions walk the full game tree exactly (no sampling).

    nash_conv(sigma)      = BR_0(sigma_1) + BR_1(sigma_0)        (zero-sum: u_0 + u_1 = 0)
    exploitability(sigma) = nash_conv / 2                           (OpenSpiel's convention)

Both are 0 exactly at a Nash equilibrium and positive otherwise.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from cfrmm.game import CHANCE, Game, State
from cfrmm.policy import Policy, action_probs


def expected_values(game: Game, policy: Policy) -> np.ndarray:
    """Exact (u_0, u_1) when BOTH players follow `policy`."""

    def ev(s: State) -> np.ndarray:
        if s.is_terminal():
            return np.array(s.returns())
        p = s.current_player()
        acts = s.legal_actions()
        if p == CHANCE:
            return sum(prob * ev(s.child(a)) for a, prob in s.chance_outcomes())
        probs = action_probs(policy, s, p)
        return sum(pr * ev(s.child(a)) for a, pr in zip(acts, probs))

    return ev(game.initial_state())


def best_response(game: Game, policy: Policy, br_player: int) -> tuple[float, Policy]:
    """Exact best response of `br_player` against the opponent's part of `policy`.

    Returns (value of the best response, the best-response policy for br_player).

    The key idea: the best responder does NOT see hidden information. At an
    infoset I it must pick ONE action for every history h in I, so it picks

        argmax_a  sum_{h in I}  pi_{-i}(h) * value(h -> a)

    where pi_{-i}(h) is the probability that the opponent and chance reach h.
    """
    # Pass 1: for each of br_player's infosets, list (history, opponent+chance reach).
    members: dict[str, list[tuple[State, float]]] = defaultdict(list)

    def collect(s: State, reach: float) -> None:
        if s.is_terminal():
            return
        p = s.current_player()
        acts = s.legal_actions()
        if p == CHANCE:
            for a, prob in s.chance_outcomes():
                collect(s.child(a), reach * prob)
        elif p == br_player:
            members[s.infoset_key(p)].append((s, reach))
            for a in acts:  # our own choices don't change pi_{-i}
                collect(s.child(a), reach)
        else:
            for a, pr in zip(acts, action_probs(policy, s, p)):
                collect(s.child(a), reach * pr)

    collect(game.initial_state(), 1.0)

    # Pass 2: values, with best actions decided per INFOSET and memoised.
    best: dict[str, int] = {}

    def value(s: State) -> float:
        if s.is_terminal():
            return s.returns()[br_player]
        p = s.current_player()
        acts = s.legal_actions()
        if p == CHANCE:
            return sum(prob * value(s.child(a)) for a, prob in s.chance_outcomes())
        if p == br_player:
            return value(s.child(acts[best_index(s.infoset_key(p))]))
        return sum(pr * value(s.child(a)) for a, pr in zip(acts, action_probs(policy, s, p)))

    def best_index(key: str) -> int:
        if key not in best:
            hs = members[key]
            n = len(hs[0][0].legal_actions())
            scores = np.zeros(n)
            for h, reach in hs:
                if reach == 0.0:
                    continue
                for i, a in enumerate(h.legal_actions()):
                    scores[i] += reach * value(h.child(a))
            best[key] = int(np.argmax(scores))
        return best[key]

    v = value(game.initial_state())
    br_policy: Policy = {}
    for key, hs in members.items():
        n = len(hs[0][0].legal_actions())
        onehot = np.zeros(n)
        onehot[best_index(key)] = 1.0
        br_policy[key] = onehot
    return v, br_policy


def nash_conv(game: Game, policy: Policy) -> float:
    v0, _ = best_response(game, policy, 0)
    v1, _ = best_response(game, policy, 1)
    return v0 + v1


def exploitability(game: Game, policy: Policy) -> float:
    """Mean over the two players of how much a best responder gains. 0 at Nash."""
    return nash_conv(game, policy) / 2.0


def best_response_value_WRONG_per_history(game: Game, policy: Policy, br_player: int) -> float:
    """THE CLASSIC BUG, kept here on purpose for teaching. Do not use.

    Picks the best action separately at every history, i.e. lets the best
    responder see the hidden state (the opponent's card). That is a "clairvoyant"
    response, not a best response, so it overstates exploitability.
    """

    def value(s: State) -> float:
        if s.is_terminal():
            return s.returns()[br_player]
        p = s.current_player()
        acts = s.legal_actions()
        if p == CHANCE:
            return sum(prob * value(s.child(a)) for a, prob in s.chance_outcomes())
        if p == br_player:
            return max(value(s.child(a)) for a in acts)  # <-- peeks at the hidden state
        return sum(pr * value(s.child(a)) for a, pr in zip(acts, action_probs(policy, s, p)))

    return value(game.initial_state())
