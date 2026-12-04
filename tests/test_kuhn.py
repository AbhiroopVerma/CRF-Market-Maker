"""Tests that catch the SILENT CFR bugs (most CFR bugs don't crash, they plateau).

Run with:  python -m pytest -q
"""

import numpy as np
import pytest

from cfrmm.game import CHANCE
from cfrmm.games import KuhnPoker
from cfrmm.games.kuhn_reference import GAME_VALUE_P0, nash_bet_probs
from cfrmm.evaluation import (
    best_response,
    best_response_value_WRONG_per_history,
    expected_values,
    exploitability,
)
from cfrmm.policy import all_infosets, uniform_policy
from cfrmm.solvers import CFRSolver

GAME = KuhnPoker()


def walk(s, fn):
    fn(s)
    if not s.is_terminal():
        for a in s.legal_actions():
            walk(s.child(a), fn)


def test_every_terminal_is_zero_sum():
    def check(s):
        if s.is_terminal():
            assert sum(s.returns()) == pytest.approx(0.0)

    walk(GAME.initial_state(), check)


def test_chance_probabilities_sum_to_one():
    def check(s):
        if not s.is_terminal() and s.current_player() == CHANCE:
            assert sum(p for _, p in s.chance_outcomes()) == pytest.approx(1.0)

    walk(GAME.initial_state(), check)


def test_infoset_keys_hide_the_opponent_card():
    # Same own card + same history must give the same key whatever the opponent holds.
    keys = {}

    def check(s):
        if s.is_terminal() or s.current_player() == CHANCE:
            return
        p = s.current_player()
        visible = (s.deal[p], s.history)
        keys.setdefault(visible, set()).add(s.infoset_key(p))

    walk(GAME.initial_state(), check)
    assert all(len(v) == 1 for v in keys.values())
    assert len(all_infosets(GAME)) == 12


def test_uniform_policy_exploitability_matches_openspiel():
    # OpenSpiel: exploitability(kuhn, uniform) = 0.458333 (nash_conv = 0.916667)
    assert exploitability(GAME, uniform_policy(GAME)) == pytest.approx(11 / 24)


def test_exact_nash_has_zero_exploitability_for_every_alpha():
    for alpha in [0.0, 0.1, 1 / 3]:
        pol = {k: np.array([1 - b, b]) for k, b in nash_bet_probs(alpha).items()}
        assert exploitability(GAME, pol) == pytest.approx(0.0, abs=1e-12)
        assert expected_values(GAME, pol)[0] == pytest.approx(GAME_VALUE_P0)


def test_per_history_best_response_overstates():
    pol = {k: np.array([1 - b, b]) for k, b in nash_bet_probs(0.2).items()}
    for p in (0, 1):
        right, _ = best_response(GAME, pol, p)
        wrong = best_response_value_WRONG_per_history(GAME, pol, p)
        assert wrong > right + 0.1


@pytest.mark.parametrize("alternating", [False, True])
def test_cfr_converges_on_kuhn(alternating):
    solver = CFRSolver(GAME, alternating=alternating)
    solver.iterate(2000)
    avg = solver.average_policy()
    assert expected_values(GAME, avg)[0] == pytest.approx(GAME_VALUE_P0, abs=1e-3)
    assert exploitability(GAME, avg) < (1e-3 if alternating else 6e-3)
