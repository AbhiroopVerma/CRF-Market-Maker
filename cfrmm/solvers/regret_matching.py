"""Regret matching on a one-shot matrix game (no tree yet).

This is the warm-up before CFR: CFR is literally "run this at every infoset".
Rock-paper-scissors is the standard demo because its unique Nash is (1/3, 1/3, 1/3),
so you can see the current strategy cycle while the average converges.
"""

from __future__ import annotations

import numpy as np

from cfrmm.solvers.cfr import regret_matching

# Row player's payoff. Actions: 0 = rock, 1 = paper, 2 = scissors.
RPS = np.array(
    [
        [0, -1, 1],
        [1, 0, -1],
        [-1, 1, 0],
    ],
    dtype=float,
)


def selfplay(A: np.ndarray, T: int, init_regrets=None) -> dict[str, np.ndarray]:
    """Both players run regret matching against each other in a zero-sum matrix game.

    A[i, j] is the row player's payoff; the column player gets -A[i, j].
    Returns the per-iteration current and average strategies of the row player,
    and the exploitability of the average strategy profile.
    """
    n, m = A.shape
    R1 = np.zeros(n) if init_regrets is None else np.array(init_regrets[0], float)
    R2 = np.zeros(m) if init_regrets is None else np.array(init_regrets[1], float)
    S1, S2 = np.zeros(n), np.zeros(m)
    cur, avg, expl = [], [], []
    for _ in range(T):
        x, y = regret_matching(R1), regret_matching(R2)
        u1 = A @ y  # row player's value of each pure action vs y
        u2 = -(x @ A)  # column player's value of each pure action vs x
        R1 += u1 - x @ u1  # regret = "what I'd have got" - "what I got"
        R2 += u2 - y @ u2
        S1 += x
        S2 += y
        xb, yb = S1 / S1.sum(), S2 / S2.sum()
        cur.append(x)
        avg.append(xb)
        # exploitability of (xb, yb): mean best-response gain. Game value of RPS is 0.
        expl.append(((A @ yb).max() + (-(xb @ A)).max()) / 2)
    return {"current": np.array(cur), "average": np.array(avg), "exploitability": np.array(expl)}
