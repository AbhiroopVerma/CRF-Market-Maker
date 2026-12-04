"""Kuhn poker: the "hello world" of imperfect-information games.

Rules
-----
* 3 cards: J < Q < K. Each player antes 1 chip and gets one card; the third is unseen.
* Player 0 acts first: pass (check) or bet 1.
* Then:
    p  -> player 1: pass  -> showdown for 1         ("pp")
                    bet   -> player 0: pass (fold) -> P1 wins 1   ("pbp")
                                       bet  (call) -> showdown for 2 ("pbb")
    b  -> player 1: pass (fold) -> P0 wins 1         ("bp")
                    bet  (call) -> showdown for 2    ("bb")

Actions are just two ints: 0 = PASS (check / fold), 1 = BET (bet / call).
A history string like "pb" means: P0 passed, then P1 bet.

Known facts we validate against
-------------------------------
* Game value for player 0 is -1/18 ~ -0.0556 (the first mover is at a disadvantage).
* The equilibria form a one-parameter family (alpha in [0, 1/3]) for player 0;
  player 1's equilibrium strategy is unique.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations

from cfrmm.game import CHANCE, Game, State

PASS, BET = 0, 1
CARD_NAMES = "JQK"
DEALS = list(permutations(range(3), 2))  # 6 equally likely (card_p0, card_p1)
TERMINALS = {"pp", "bp", "bb", "pbp", "pbb"}


@dataclass(frozen=True)
class KuhnState(State):
    deal: tuple[int, int] | None = None  # None until chance has dealt
    history: str = ""  # 'p'/'b' characters

    # ---- whose turn ------------------------------------------------------
    def is_terminal(self) -> bool:
        return self.history in TERMINALS

    def current_player(self) -> int:
        if self.deal is None:
            return CHANCE
        return len(self.history) % 2  # P0 acts at even depth, P1 at odd

    # ---- actions -----------------------------------------------------------
    def legal_actions(self) -> list[int]:
        if self.deal is None:
            return list(range(len(DEALS)))
        return [PASS, BET]

    def chance_outcomes(self) -> list[tuple[int, float]]:
        assert self.deal is None
        return [(i, 1.0 / len(DEALS)) for i in range(len(DEALS))]

    def child(self, action: int) -> "KuhnState":
        if self.deal is None:
            return KuhnState(DEALS[action], "")
        return KuhnState(self.deal, self.history + ("p" if action == PASS else "b"))

    # ---- what each player can see -----------------------------------------
    def infoset_key(self, player: int) -> str:
        # Own card + public betting history. NOT the opponent's card.
        return CARD_NAMES[self.deal[player]] + "|" + self.history

    # ---- payoffs --------------------------------------------------------------
    def returns(self) -> tuple[float, float]:
        h = self.history
        assert h in TERMINALS
        if h == "bp":  # P1 folded
            u0 = 1.0
        elif h == "pbp":  # P0 folded
            u0 = -1.0
        else:  # showdown
            stake = 2.0 if "b" in h else 1.0
            u0 = stake if self.deal[0] > self.deal[1] else -stake
        return (u0, -u0)

    def action_name(self, action: int) -> str:
        if self.deal is None:
            a, b = DEALS[action]
            return f"deal {CARD_NAMES[a]}{CARD_NAMES[b]}"
        return "pass" if action == PASS else "bet"


class KuhnPoker(Game):
    name = "kuhn_poker"

    def initial_state(self) -> KuhnState:
        return KuhnState()
