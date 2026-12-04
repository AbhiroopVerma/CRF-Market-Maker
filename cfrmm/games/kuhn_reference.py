"""The analytical Nash equilibrium family of Kuhn poker (Kuhn, 1950).

Player 0 (first to act) has a one-parameter family, alpha in [0, 1/3]:
    J, first action      : bet with prob alpha        (bluff)
    Q, first action      : always check
    K, first action      : bet with prob 3*alpha      (sometimes slow-play)
    after check-bet, J   : fold
    after check-bet, Q   : call with prob alpha + 1/3
    after check-bet, K   : call
Player 1's equilibrium is unique:
    facing a bet  : J fold, Q call 1/3, K call
    after a check : J bet 1/3 (bluff), Q check, K bet
Game value for player 0: -1/18.
"""

from __future__ import annotations

import numpy as np

GAME_VALUE_P0 = -1.0 / 18.0


def nash_bet_probs(alpha: float) -> dict[str, float]:
    """Probability of action BET (bet / call) at every infoset."""
    return {
        # player 0
        "J|": alpha, "Q|": 0.0, "K|": 3 * alpha,
        "J|pb": 0.0, "Q|pb": alpha + 1 / 3, "K|pb": 1.0,
        # player 1
        "J|b": 0.0, "Q|b": 1 / 3, "K|b": 1.0,
        "J|p": 1 / 3, "Q|p": 0.0, "K|p": 1.0,
    }


def compare_to_nash(policy: dict[str, np.ndarray]) -> list[tuple[str, float, float]]:
    """Read alpha off the solver's J-bluff frequency, then compare every infoset."""
    alpha = float(policy["J|"][1])
    ref = nash_bet_probs(alpha)
    return [(k, float(policy[k][1]), ref[k]) for k in ref]
