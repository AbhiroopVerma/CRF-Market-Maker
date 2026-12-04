"""The Game / State interface.

This is the ONE contract in the whole project. Every solver (CFR, CFR+, MCCFR),
every evaluator (best response, exploitability) and every RL wrapper talks only
to this interface. Kuhn poker, Leduc poker and the market-making games all plug
in the same way, so anything validated on Kuhn is validated for the MM game too.

Conventions
-----------
* Two players, indexed 0 and 1. Chance is player CHANCE = -1.
* States are immutable: `child(a)` returns a NEW state, it never mutates.
* `returns()` is only called on terminal states and must sum to 0 (zero-sum).
* `infoset_key(p)` must contain EXACTLY what player p can see, nothing more.
  If it leaks hidden info (the opponent's card, the true value V), the solver
  "cheats" and every number downstream is fake.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

CHANCE = -1


class State(ABC):
    @abstractmethod
    def is_terminal(self) -> bool: ...

    @abstractmethod
    def current_player(self) -> int:
        """0, 1, or CHANCE."""

    @abstractmethod
    def legal_actions(self) -> list[int]: ...

    def chance_outcomes(self) -> list[tuple[int, float]]:
        """(action, probability) pairs. Only valid at chance nodes."""
        raise NotImplementedError

    @abstractmethod
    def child(self, action: int) -> "State": ...

    @abstractmethod
    def infoset_key(self, player: int) -> str: ...

    @abstractmethod
    def returns(self) -> tuple[float, float]: ...

    def action_name(self, action: int) -> str:
        return str(action)


class Game(ABC):
    name: str = "game"
    num_players: int = 2

    @abstractmethod
    def initial_state(self) -> State: ...
