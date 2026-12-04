# %% [markdown]
# # E1 · Part 1: Kuhn poker, and a CFR solver built from scratch
#
# **Goal of E1:** prove that our solver finds Nash equilibria and that our exploitability number is correct, *before* we point it at the market-making game.
#
# Why bother? The headline claims of this project are "the CFR market maker is (near) unexploitable" and "RL can't beat it". Both are numbers produced by two pieces of code: the **solver** (CFR) and the **evaluator** (exact best response → exploitability). If either is subtly wrong, every result downstream is fake, and most CFR bugs don't crash. They just make exploitability plateau at some plausible-looking number.
#
# So we validate on a game where the answer is known in closed form: **Kuhn poker**. Its game value is exactly $-1/18$ for the first player, and its full set of equilibria was worked out by hand in 1950. If our code reproduces those, we trust it. Part 2 (next notebook) does the same on **Leduc poker**, which is bigger and stress-tests the bookkeeping.
#
# **What you'll be able to do after this notebook**
# 1. Describe any game (poker, or our market-making game) as a tree with chance, players, information sets and payoffs.
# 2. Define Nash equilibrium, best response and exploitability precisely, and say why exploitability is *the* yardstick.
# 3. Explain regret matching and why the *average* strategy converges to Nash (with the 5-line proof).
# 4. Read our CFR code line by line and know what every reach-probability weight is doing.
# 5. Spot the classic silent bugs.
#
# | § | Section |
# |---|---|
# | 1 | Games as trees |
# | 2 | Information sets: what you can't see |
# | 3 | Strategies, Nash, exploitability |
# | 4 | Regret matching on rock-paper-scissors |
# | 5 | CFR: regret matching at every infoset |
# | 6 | Best response done right (and the classic bug) |
# | 7 | **The experiment:** CFR on Kuhn |
# | 8 | Reading the equilibrium: bluffing and the indifference principle |
# | 9 | Scorecard, and questions for you |

# %%
import sys, pathlib, json, time
sys.path.insert(0, str(pathlib.Path.cwd().parent))  # so `import cfrmm` works from notebooks/

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Markdown

from cfrmm.game import CHANCE
from cfrmm.games import KuhnPoker
from cfrmm.games.kuhn import DEALS, CARD_NAMES
from cfrmm.games.kuhn_reference import GAME_VALUE_P0, nash_bet_probs, compare_to_nash
from cfrmm.policy import uniform_policy, all_infosets
from cfrmm.evaluation import (expected_values, best_response, exploitability,
                              best_response_value_WRONG_per_history)
from cfrmm.solvers import CFRSolver
from cfrmm.solvers.regret_matching import RPS, selfplay
from cfrmm import plotting as P

P.use_style()
RESULTS = pathlib.Path("../results/E1"); RESULTS.mkdir(parents=True, exist_ok=True)
game = KuhnPoker()

# %% [markdown]
# ---
# ## 1. Games as trees
#
# An **extensive-form game** is a tree. Every node is a **history** $h$: the full sequence of everything that has happened so far (including things some players can't see). At each non-terminal node, exactly one of three things acts:
#
# - **a player** $i \in \{0, 1\}$ picks an action,
# - **chance** picks an outcome with fixed, known probabilities (dealing cards, drawing the true value $V$),
# - or the node is **terminal** $z$, and each player gets a payoff $u_i(z)$.
#
# We only deal with **two-player zero-sum** games: $u_0(z) + u_1(z) = 0$ at every leaf. That's what gives CFR its guarantees (and why the plan builds a "zero-sum trick" into the market-making game).
#
# ### Kuhn poker
# Three cards J < Q < K. Both players ante 1 chip and get one card; the third card is never seen. Player 0 acts first.
#
# ```
# chance deals (c0, c1), 6 deals, prob 1/6 each
# └── P0: pass ─┬─ P1: pass  → showdown, pot 1        "pp"
#               └─ P1: bet   ─┬─ P0: pass (fold) → P1 wins 1   "pbp"
#                             └─ P0: bet  (call) → showdown, 2  "pbb"
#     P0: bet  ─┬─ P1: pass (fold) → P0 wins 1       "bp"
#               └─ P1: bet  (call) → showdown, 2     "bb"
# ```
#
# Two actions everywhere: `0 = pass` (check or fold) and `1 = bet` (bet or call). A history string like `"pb"` means P0 passed and then P1 bet.
#
# **Map to our project.** In the market-making game the tree looks the same, just bigger: chance draws the true value $V$ and the trader's type; the MM's "action" is a quote $(b, a)$; the trader's action is buy / sell / pass; the terminal payoff is the PnL at settlement. Same interface, same solver.

# %%
def enumerate_tree(state, depth=0, rows=None):
    rows = [] if rows is None else rows
    if state.is_terminal():
        rows.append(("terminal", state.history, state.returns()))
    elif state.current_player() == CHANCE:
        rows.append(("chance", "", None))
    else:
        rows.append((f"P{state.current_player()}", state.history, None))
    if not state.is_terminal():
        for a in state.legal_actions():
            enumerate_tree(state.child(a), depth + 1, rows)
    return rows

rows = enumerate_tree(game.initial_state())
kinds = pd.Series([r[0] for r in rows]).value_counts()
print("node counts:", dict(kinds), " total:", len(rows))

# Payoffs for one deal: P0 holds K, P1 holds J
print("chance outcome -> deal (P0 card, P1 card):", {i: CARD_NAMES[a] + CARD_NAMES[b] for i, (a, b) in enumerate(DEALS)})
s = game.initial_state().child(DEALS.index((2, 0)))   # P0 = K, P1 = J
for h in ["pp", "pbp", "pbb", "bp", "bb"]:
    t = s
    for ch in h:
        t = t.child(0 if ch == "p" else 1)
    print(f"  deal KJ, history {h:>3}: returns (P0, P1) = {t.returns()}")

# %% [markdown]
# 6 deals × 5 terminal sequences = 30 leaves. Every leaf sums to zero (there's a test for that: `tests/test_kuhn.py::test_every_terminal_is_zero_sum`).
#
# ---
# ## 2. Information sets: what you can't see
#
# Poker isn't chess: you don't see the opponent's card. Formally, player $i$'s **information set** $I$ is the set of histories that $i$ cannot tell apart given what they've observed. A strategy has to choose the *same* action distribution at every history in $I$, because the player literally can't know which one they're in.
#
# Example: P0 holding K at the first decision is at one of two histories, deal (K, J) or deal (K, Q). Both are in the infoset we key as `"K|"`. After P0 passes and P1 bets, P0 is at `"K|pb"`, again two histories.
#
# In code an infoset is just a string key built from **exactly** what the player sees: own card + public betting. If the key ever includes the opponent's card, the solver is playing with a see-through deck and every number looks great and means nothing. In the MM game this is *the* bug to fear: if the MM's key contains $V$ or the trader's type, the MM "knows" the answer.
#
# **Perfect recall** (which all our games have): players never forget their own past actions or observations. This is what makes the infoset tree well-structured, and CFR's guarantees need it.

# %%
members = {}
def collect(s):
    if s.is_terminal(): return
    p = s.current_player()
    if p != CHANCE:
        deal = CARD_NAMES[s.deal[0]] + CARD_NAMES[s.deal[1]]
        members.setdefault((p, s.infoset_key(p)), []).append(f"{deal}·{s.history or '∅'}")
    for a in s.legal_actions(): collect(s.child(a))
collect(game.initial_state())

df_info = pd.DataFrame(
    [(f"P{p}", k, len(v), ", ".join(v)) for (p, k), v in sorted(members.items())],
    columns=["player", "infoset key", "# histories", "histories inside (deal·betting)"])
df_info

# %% [markdown]
# 12 infosets, each containing 2 histories (the two cards the opponent might hold). So the whole strategy of Kuhn poker is just **12 probabilities** (P(bet) at each infoset). That's all CFR has to find.
#
# ---
# ## 3. Strategies, Nash equilibrium, and the number we live by
#
# **Behavioural strategy.** $\sigma_i(I)$ is a probability distribution over actions at each of $i$'s infosets. A **profile** $\sigma = (\sigma_0, \sigma_1)$ is one strategy per player. In code: `policy: dict[infoset_key -> np.array of probs]`.
#
# **Reach probability.** $\pi^\sigma(h)$ = product of every action probability on the path from the root to $h$ (chance included). It factors by who chose each action:
# $$\pi^\sigma(h) = \pi_0^\sigma(h)\,\pi_1^\sigma(h)\,\pi_c(h), \qquad \pi_{-i}^\sigma(h) = \text{everything except } i\text{'s own factor}.$$
# Keep this split in your head; CFR is basically careful bookkeeping of $\pi_i$ vs $\pi_{-i}$.
#
# **Expected utility.** $u_i(\sigma) = \sum_{z} \pi^\sigma(z)\, u_i(z)$.
#
# **Best response.** $\mathrm{BR}_i(\sigma_{-i}) = \arg\max_{\sigma_i'} u_i(\sigma_i', \sigma_{-i})$: the best you can do knowing exactly what the opponent will do (but still not seeing their card!).
#
# **Nash equilibrium.** A profile where nobody gains by deviating alone:
# $$u_i(\sigma) \ge u_i(\sigma_i', \sigma_{-i}) \quad \forall i, \forall \sigma_i'.$$
#
# **Why zero-sum is special (minimax theorem).** In two-player zero-sum games every equilibrium gives the *same* value $v^*$ (the **game value**), and equilibria are interchangeable: mix P0's strategy from one equilibrium with P1's from another and you still have an equilibrium. So "the Nash strategy" is a safe thing to play: it guarantees at least $v^*$ *whatever* the opponent does. For Kuhn, $v^* = -1/18 \approx -0.0556$ per hand for P0 (acting first is a disadvantage).
#
# **Why mixing is necessary.** If P0 never bets with J, then a bet from P0 means Q or K, and P1 can fold every weak hand and only call with K. Pure strategies are predictable, and predictable is exploitable. Equilibrium strategies mix (bluff) *exactly* enough that the opponent can't profit from reading them.
#
# ### Exploitability: the yardstick
# $$\text{NashConv}(\sigma) = \sum_i \Big[\, u_i\big(\mathrm{BR}_i(\sigma_{-i}), \sigma_{-i}\big) - u_i(\sigma) \Big], \qquad \text{Exploitability}(\sigma) = \tfrac{1}{2}\,\text{NashConv}(\sigma).$$
# In zero-sum, $u_0(\sigma) + u_1(\sigma) = 0$, so NashConv is just "BR value of P0 + BR value of P1". It's **0 exactly at Nash** and positive otherwise. It answers: *"if an opponent knew my strategy and played perfectly against it, how much would they win on average?"*
#
# Watch the factor of 2: OpenSpiel's `exploitability` is the mean (our definition) and its `nash_conv` is the sum. In the MM game we'll report it in **price ticks per game**.
#
# **Sanity check #1: the uniform random policy.** Exploitability of "always 50/50" on Kuhn is a published number (OpenSpiel's test suite: 0.458333 = 11/24). Our evaluator should hit it exactly.

# %%
uni = uniform_policy(game)
v0, br0 = best_response(game, uni, 0)
v1, br1 = best_response(game, uni, 1)
print(f"BR value for P0 vs uniform P1: {v0:.6f}")
print(f"BR value for P1 vs uniform P0: {v1:.6f}")
print(f"exploitability(uniform) = {(v0 + v1) / 2:.6f}   (expected 11/24 = {11/24:.6f})")
print("\nP1's best response to uniform P0 (P(bet/call) per infoset):")
print({k: int(v[1]) for k, v in sorted(br1.items())})

# %% [markdown]
# **Check one of those by hand.** P1 holds Q and P0 has bet (infoset `"Q|b"`). Uniform P0 bets with every card w.p. ½, so given P1 holds Q, P0 holds J or K with equal probability (the bet tells P1 nothing). Calling: +2 vs J, −2 vs K → EV 0. Folding: −1. So call. ✔ The code says `Q|b: 1`.
#
# Notice *how* that worked: we summed over **both** histories in the infoset, weighted by how likely each is ($\pi_{-i}$). We did **not** decide separately for "P0 has J" and "P0 has K". That's the whole point of §6.
#
# ---
# ## 4. Regret matching: the engine, on rock-paper-scissors
#
# Before trees, the one-shot version. Play a game repeatedly. After round $t$, ask for each action $a$: *"how much better would I have done playing $a$ instead of what I actually played?"*
# $$r^t(a) = u(a, \sigma_{-i}^t) - u(\sigma^t), \qquad R^T(a) = \sum_{t=1}^T r^t(a) \quad\text{(cumulative regret)}.$$
# **Regret matching** (Hart & Mas-Colell, 2000): play each action in proportion to its positive cumulative regret,
# $$\sigma^{T+1}(a) = \frac{R^{T,+}(a)}{\sum_b R^{T,+}(b)}, \qquad x^+ = \max(x, 0),$$
# and uniform if no regret is positive. Intuition: "do more of what you wish you'd done."
#
# **Guarantee (no-regret):** average regret $\max_a R^T(a)/T \le \Delta\sqrt{|A|}/\sqrt{T} \to 0$, against *any* opponent, even an adversarial one.
#
# ### Why that gives Nash (the folk theorem, 5 lines)
# Let both players run a no-regret algorithm in a zero-sum game with payoff $u(x, y)$ to player 0, and suppose both average regrets are $\le \varepsilon$. Let $\bar x, \bar y$ be the **average** strategies. Because $u$ is linear in each argument, $\frac1T\sum_t u(x, y^t) = u(x, \bar y)$. So:
#
# 1. P0's regret bound: $\max_x u(x, \bar y) \le \frac1T \sum_t u(x^t, y^t) + \varepsilon$
# 2. P1's regret bound (P1's payoff is $-u$): $-\min_y u(\bar x, y) \le -\frac1T \sum_t u(x^t, y^t) + \varepsilon$
# 3. Add them: $\max_x u(x, \bar y) - \min_y u(\bar x, y) \le 2\varepsilon$.
# 4. The left side is exactly NashConv$(\bar x, \bar y)$ (add and subtract $u(\bar x, \bar y)$).
# 5. So the average profile is a $2\varepsilon$-Nash, i.e. exploitability $\le \varepsilon \to 0$. ∎
#
# Notice what the proof is about: the **average** strategies. Nothing says the *current* strategy $x^t$ converges, and in general it doesn't: it cycles. That is the single most important fact in this notebook, and it's also the story of experiment **E7b** (naive self-play RL learns a *current* strategy, so it cycles and stays exploitable).
#
# RPS has a unique Nash: (⅓, ⅓, ⅓). Start both players from regrets slightly tilted toward rock and watch.

# %%
T_rps = 5000
run = selfplay(RPS, T_rps, init_regrets=([1.0, 0, 0], [0, 0, 0]))
t = np.arange(1, T_rps + 1)

fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
ax = axes[0]
ax.plot(t, run["current"][:, 0], color=P.BLUE, lw=1.2, label="current strategy")
ax.plot(t, run["average"][:, 0], color=P.ORANGE, label="average strategy")
ax.axhline(1/3, color=P.REFERENCE, ls="--", lw=1, label="Nash: 1/3")
ax.set_xscale("log"); ax.set_ylim(-0.03, 1.03)
ax.set_title("Rock-paper-scissors: P(rock) for player 0")
ax.set_xlabel("iteration t"); ax.set_ylabel("P(rock)")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)

ax = axes[1]
ax.loglog(t, run["exploitability"], color=P.ORANGE, label="average strategy")
ax.loglog(t, run["exploitability"][9] * np.sqrt(10 / t), color=P.REFERENCE, ls="--", lw=1, label="∝ 1/√T")
ax.set_title("Exploitability of the average profile")
ax.set_xlabel("iteration t"); ax.set_ylabel("exploitability")
ax.legend()
fig.tight_layout()
fig.savefig(RESULTS / "rps_regret_matching.png", dpi=150)
print("current strategy (rock, paper, scissors) every 150 iterations near the end:\n", run["current"][-1500::150].round(2))
print("average after", T_rps, "iterations:", run["average"][-1].round(4))

# %% [markdown]
# The blue line (what each player is *currently* playing) swings between pure rock/paper/scissors forever: each player chases the other's last move. The orange line (the running average) settles at ⅓, and its exploitability falls roughly like $1/\sqrt T$, exactly as the theory predicts.
#
# ---
# ## 5. CFR: regret matching at every information set
#
# In a tree, we'd like to run regret matching independently at every infoset. Two problems: (1) the value of an action at $I$ depends on what happens *after* it, and (2) $I$ contains several histories reached with different probabilities. CFR's answer is the **counterfactual value**:
# $$v_i(\sigma, I, a) \;=\; \sum_{h \in I} \;\pi_{-i}^\sigma(h) \sum_{z \sqsupseteq ha} \pi^\sigma(ha, z)\, u_i(z).$$
# In words: the expected payoff of playing $a$ at $I$ and following $\sigma$ afterwards, where each history in $I$ is weighted by how likely the **opponent and chance** are to have led there. Player $i$'s *own* probability of reaching $I$ is left out, as if $i$ had steered there on purpose. Hence "counterfactual": *if I were here, how good would each action be?*
#
# Why drop $\pi_i$? If we weighted by our own reach, infosets we currently avoid would get ~zero weight and never learn; worse, the regret bound below wouldn't decompose. The opponent's and chance's probabilities are what make one history in $I$ more relevant than another; ours are the same for every $h \in I$ anyway (perfect recall), so they'd only rescale the whole infoset.
#
# **Per-iteration update** at every infoset $I$ of player $i$, with $v_i(\sigma^t, I) = \sum_a \sigma^t(I,a)\,v_i(\sigma^t, I, a)$:
# $$R^T(I, a) = \sum_{t=1}^{T} \Big[ v_i(\sigma^t, I, a) - v_i(\sigma^t, I) \Big], \qquad \sigma^{T+1}(I, \cdot) = \text{RegretMatching}\big(R^T(I, \cdot)\big).$$
#
# **The theorem that makes it work** (Zinkevich et al., 2007): player $i$'s overall regret (over whole strategies, in the full game) is bounded by the sum of these local counterfactual regrets:
# $$R_i^T \;\le\; \sum_{I \in \mathcal I_i} R^{T,+}(I) \quad\Longrightarrow\quad \frac{R_i^T}{T} \le \frac{\Delta\, |\mathcal I_i|\, \sqrt{|A|}}{\sqrt T}.$$
# So minimising regret *locally* at every infoset minimises it *globally*, and then the folk theorem from §4 says the average strategy is an $\varepsilon$-Nash with $\varepsilon = O(1/\sqrt T)$.
#
# **The average strategy** must be weighted by our *own* reach:
# $$\bar\sigma^T(I, a) = \frac{\sum_t \pi_i^{\sigma^t}(I)\,\sigma^t(I, a)}{\sum_t \pi_i^{\sigma^t}(I)}.$$
# Why: the folk theorem averages *whole strategies*. "Play $\sigma^1$ or $\sigma^2$ or … uniformly at random" corresponds, at an infoset deep in the tree, to weighting each $\sigma^t$ by how often it actually gets there. If $\sigma^t$ almost never reaches $I$, what it says at $I$ barely matters to the mixture.
#
# **Cheat sheet (memorise this, it's the #1 source of bugs):**
#
# | quantity | weighted by | in code |
# |---|---|---|
# | regrets $R(I,a)$ | $\pi_{-i}$: opponent × chance | `cf_reach = prod(pi without slot p)` |
# | average strategy $\bar\sigma(I,a)$ | $\pi_i$: your own reach | `pi[p] * sigma` |
#
# ### The code
# `pi` is a length-3 vector `[π₀, π₁, π_chance]`. Walking down the tree we multiply the mover's slot by the probability of the action taken. Here's the actual core (pulled straight from `cfrmm/solvers/cfr.py`, so it can't drift from what runs):
#
# <<source cfrmm.solvers.cfr:CFRSolver._cfr>>
#
# Line by line:
# - **Terminal:** return the payoff vector $(u_0, u_1)$.
# - **Chance:** average children by chance probability, and multiply the chance slot of `pi` (this is how chance ends up inside $\pi_{-i}$).
# - **Decision node:** look up the infoset's node, get the current strategy $\sigma^t$ by regret matching, recurse into each action to get `action_values`, then `node_value = σ · action_values`.
# - `action_values[:, p] - node_value[p]` is the instantaneous regret for each action at *this history*; multiplying by `cf_reach` and summing over all histories of the infoset (they each get visited) gives exactly the counterfactual regret above.
# - `strategy_sum += pi[p] * sigma` accumulates the own-reach-weighted average.
# - `if p in self._update` only matters for alternating updates (below): on a walk that's updating P0, P1's nodes are traversed but not changed.
#
# Two details worth knowing:
# - **Freezing $\sigma^t$.** An infoset is visited once per history inside it. All of those visits must use the *same* $\sigma^t$, even though we're adding to `regret_sum` as we go. `InfosetNode.current_strategy` caches it per tree-walk. (The well-known Neller & Lanctot tutorial code recomputes it mid-walk; it still converges, but it isn't textbook CFR. Small things like this are why we validate.)
# - **Simultaneous vs alternating updates.** *Simultaneous*: one walk per iteration updates both players. *Alternating*: walk once updating only P0, then once updating only P1, so P1 already responds to P0's newest strategy. Same guarantee, usually much faster in practice; OpenSpiel uses alternating by default, and CFR+ (week 4) requires it. We'll run both.
#
# ---
# ## 6. Best response done right, and the classic bug
#
# Exploitability needs an **exact** best response. The best responder knows the opponent's *strategy*, but still doesn't see the opponent's *card*. So at each of its infosets it picks one action for all histories inside, scoring each action by
# $$\text{score}(a) = \sum_{h \in I} \pi_{-i}(h)\cdot \text{value}(h \to a),$$
# where $\text{value}(\cdot)$ itself uses best-response choices deeper in the tree (memoised per infoset; perfect recall makes this well defined).
#
# <<source cfrmm.evaluation:best_response>>
#
# **The bug:** compute "max over actions" *separately at every history*. That lets the responder act differently when the opponent holds J vs K, i.e. it **sees through the cards**. It's not a best response, it's a cheater, and it overstates exploitability. Let's run both on an *exact* Nash equilibrium, where the true answer is 0.

# %%
nash_policy = {k: np.array([1 - b, b]) for k, b in nash_bet_probs(alpha=0.2).items()}
right = [best_response(game, nash_policy, p)[0] for p in (0, 1)]
wrong = [best_response_value_WRONG_per_history(game, nash_policy, p) for p in (0, 1)]
print(f"value of exact Nash for P0: {expected_values(game, nash_policy)[0]:+.6f}  (−1/18 = {-1/18:+.6f})")
print(f"correct BR values : P0 {right[0]:+.4f}, P1 {right[1]:+.4f}  → exploitability {sum(right)/2:.6f}")
print(f"per-history 'BR'  : P0 {wrong[0]:+.4f}, P1 {wrong[1]:+.4f}  → 'exploitability' {sum(wrong)/2:.4f}  ✗")

# %% [markdown]
# The correct evaluator says the Nash strategy is unexploitable (0, up to float error) and each best responder just earns the game value. The buggy one claims a "BR" could win 0.28 chips/hand against a *perfect* strategy, because it's peeking. In the MM game this bug would make the equilibrium MM look badly exploitable and the whole project would fall apart.
#
# ---
# ## 7. The experiment: CFR on Kuhn poker
#
# **Setup.** Vanilla CFR, both update schemes, 30,000 iterations, exact exploitability of the **average** strategy at ~50 log-spaced checkpoints. For the simultaneous run we also track the **current** strategy, to see it fail to converge like in RPS. Vanilla CFR is deterministic, so no random seeds are needed (MCCFR and RL later will need 3–5 seeds).
#
# **Pass criteria from the plan:** value → −1/18; exploitability < 10⁻³ by 10k iterations; matches OpenSpiel.

# %%
CONFIG = {"experiment": "E1-kuhn", "game": "kuhn_poker", "iterations": 30_000,
          "checkpoints": 50, "variants": ["simultaneous", "alternating"]}
checkpoints = np.unique(np.concatenate([
    np.logspace(0, np.log10(CONFIG["iterations"]), CONFIG["checkpoints"]).astype(int),
    [100, 1_000, 10_000]]))  # make sure the exact "done-when" points are measured

def run_cfr(alternating, track_current=False):
    solver = CFRSolver(game, alternating=alternating)
    log, solve_time = [], 0.0
    for T in checkpoints:
        t0 = time.time()
        solver.iterate(T - solver.iteration)
        solve_time += time.time() - t0          # time spent solving only, not evaluating
        avg = solver.average_policy()
        row = {"iteration": int(T), "seconds": solve_time,
               "exploitability_avg": exploitability(game, avg),
               "value_p0_avg": expected_values(game, avg)[0]}
        if track_current:
            row["exploitability_current"] = exploitability(game, solver.current_policy())
        log.append(row)
    return solver, pd.DataFrame(log)

solver_sim, log_sim = run_cfr(alternating=False, track_current=True)
solver_alt, log_alt = run_cfr(alternating=True)

log_sim.assign(variant="simultaneous").to_csv(RESULTS / "kuhn_cfr_simultaneous.csv", index=False)
log_alt.assign(variant="alternating").to_csv(RESULTS / "kuhn_cfr_alternating.csv", index=False)
(RESULTS / "config.json").write_text(json.dumps(CONFIG, indent=2))

at = lambda log, T: log.loc[(log.iteration - T).abs().idxmin()]
summary = pd.DataFrame([
    {"variant": name, "iteration": int(at(log, T).iteration),
     "exploitability (avg)": f"{at(log, T).exploitability_avg:.2e}",
     "value P0 (avg)": f"{at(log, T).value_p0_avg:+.5f}",
     "wall-clock (s)": round(at(log, T).seconds, 1)}
    for name, log in [("simultaneous", log_sim), ("alternating", log_alt)]
    for T in (100, 1_000, 10_000, 30_000)])
display(summary)

# Empirical convergence rate: slope of log(exploitability) vs log(T) for T >= 100
for name, log in [("simultaneous", log_sim), ("alternating", log_alt)]:
    tail = log[log.iteration >= 100]
    slope = np.polyfit(np.log10(tail.iteration), np.log10(tail.exploitability_avg), 1)[0]
    print(f"{name:>12}: exploitability ∝ T^{slope:.2f}   (the theoretical bound is T^-0.50)")

# %%
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4))
ax = axes[0]
ax.loglog(log_sim.iteration, log_sim.exploitability_current, color=P.AQUA, lw=1.4, label="simultaneous: current strategy")
ax.loglog(log_sim.iteration, log_sim.exploitability_avg, color=P.BLUE, label="simultaneous: average strategy")
ax.loglog(log_alt.iteration, log_alt.exploitability_avg, color=P.ORANGE, label="alternating: average strategy")
ref = log_sim.exploitability_avg.iloc[0] / np.sqrt(log_sim.iteration)
ax.loglog(log_sim.iteration, ref, color=P.REFERENCE, ls="--", lw=1, label="∝ 1/√T")
ax.axhline(1e-3, color=P.INK_2, lw=0.8, ls=":")
ax.text(1.2, 1.15e-3, "target 10⁻³", color=P.INK_2, fontsize=8)
ax.set_title("E1 · Kuhn: exploitability vs iterations")
ax.set_xlabel("CFR iterations T"); ax.set_ylabel("exploitability (chips / hand)")
ax.legend(loc="lower left")

ax = axes[1]
ax.plot(log_sim.iteration, log_sim.value_p0_avg, color=P.BLUE, label="simultaneous")
ax.plot(log_alt.iteration, log_alt.value_p0_avg, color=P.ORANGE, label="alternating")
ax.axhline(GAME_VALUE_P0, color=P.REFERENCE, ls="--", lw=1, label="−1/18 (exact)")
ax.set_xscale("log"); ax.set_ylim(-0.08, -0.03)
ax.set_title("Game value of the average strategy (P0)")
ax.set_xlabel("CFR iterations T"); ax.set_ylabel("u₀(σ̄)")
ax.legend(loc="lower right")
fig.tight_layout()
fig.savefig(RESULTS / "kuhn_convergence.png", dpi=150)

# %% [markdown]
# **What the plot says.**
# - **Average strategies converge, current strategies don't.** The aqua line (simultaneous CFR's current strategy) bounces around 0.15–0.35 chips/hand forever, just like RPS. Always report the average.
# - **Simultaneous CFR** runs parallel to the $1/\sqrt T$ reference (fitted slope ≈ −0.5): slow but steady. It's at ~2×10⁻³ after 10k iterations, so it **misses** the plan's 10⁻³-by-10k target, and is still at ~1.3×10⁻³ after 30k.
# - **Alternating CFR** is much faster, close to $1/T$ (fitted slope ≈ −0.9), and is ~10⁻⁴ by 10k iterations. The theory only promises $1/\sqrt T$; in practice CFR usually beats its bound, and alternation helps a lot. This is a preview of week 4 (CFR+ / DCFR), where the gap gets bigger still.
# - **Value** lands on −1/18 to within ~10⁻⁵ for both. Note the value settles long before exploitability does: a strategy can earn the right value against *this* opponent and still be exploitable. That's why we never use "value looks right" as the convergence check.
#
# ---
# ## 8. Reading the equilibrium: bluffing and the indifference principle
#
# Kuhn's equilibria are a one-parameter family: P0 bluffs with J at some rate $\alpha \in [0, \frac13]$, and everything else of P0's is pinned down by $\alpha$; P1's strategy is unique. Let's read $\alpha$ off our solution and compare every infoset with the closed form.

# %%
avg = solver_alt.average_policy()
meaning = {
    "J|": "P0 opens with J (bluff)", "Q|": "P0 opens with Q", "K|": "P0 opens with K (value bet)",
    "J|pb": "P0 checked, faces bet, J: call?", "Q|pb": "P0 checked, faces bet, Q: call?", "K|pb": "P0 checked, faces bet, K: call?",
    "J|b": "P1 faces bet with J: call?", "Q|b": "P1 faces bet with Q: call?", "K|b": "P1 faces bet with K: call?",
    "J|p": "P1 after check, J: bet (bluff)?", "Q|p": "P1 after check, Q: bet?", "K|p": "P1 after check, K: bet?",
}
rows = compare_to_nash(avg)
alpha = avg["J|"][1]
df_eq = pd.DataFrame([(k, meaning[k], round(cfr_p, 4), round(ref_p, 4), f"{abs(cfr_p - ref_p):.1e}")
                      for k, cfr_p, ref_p in rows],
                     columns=["infoset", "meaning", "CFR: P(bet/call)", f"Nash family @ α={alpha:.3f}", "|diff|"])
print(f"alpha read off CFR (P0's J-bluff rate): {alpha:.4f}  (any value in [0, 1/3] is an equilibrium)")
print(f"max |diff| vs closed form: {max(abs(a - b) for _, a, b in rows):.1e}")
df_eq

# %% [markdown]
# Every infoset matches the textbook equilibrium to within ~3×10⁻⁴. Things to notice:
#
# - **Bluffing:** P0 bets J (the worst card) ~α of the time, and P1 bets J after a check ⅓ of the time. Betting your worst hand only makes sense as a bluff.
# - **Slow-playing:** P0 *checks* K sometimes (bets it only 3α ≈ 0.61), to keep P1 from reading "check = weak".
# - **The ⅓s:** P1 calls with Q exactly ⅓ of the time. That number isn't arbitrary, and deriving it is the most useful trick in game theory:
#
# ### The indifference principle
# *In a mixed equilibrium, each player's mix makes the opponent **indifferent** between the actions the opponent mixes over.* (If the opponent strictly preferred one action, they'd stop mixing.)
#
# P0 mixes between betting and checking J, so P1's calling rate $c$ with Q must make those equal for P0:
# - **P0 checks J:** P1 holds Q or K (½ each). With K, P1 bets and P0 folds → −1. With Q, P1 checks, showdown → −1. So EV = −1.
# - **P0 bets J:** vs K, P1 calls → −2. vs Q, P1 calls w.p. $c$ (→ −2) else folds (→ +1). So EV $= \tfrac12(-2) + \tfrac12\big(-2c + (1-c)\big) = -\tfrac12 - \tfrac32 c$.
# - Indifference: $-\tfrac12 - \tfrac32 c = -1 \;\Rightarrow\; c = \tfrac13$. ✔ Matches the table.
#
# **Why this matters for the market maker.** This is exactly the logic of E5 ("strategic hiding"). The informed trader mixes between trading on its signal and holding back, and the MM's quote adjustments must leave it indifferent. The MM's spread plays the role of P1's calling rate. When you see a "weird" mixed probability in the MM solution, the indifference principle is how you'll explain it.
#
# **Why does CFR pick one α out of a whole family?** Any α ∈ [0, ⅓] is an equilibrium with the same value −1/18; which one CFR lands on depends on its dynamics (initial uniform strategy, update order). That's fine: in zero-sum games all of them are equally safe. It does mean "the equilibrium strategy" isn't always unique, so for the MM game we'll describe *properties* that hold across equilibria (spread vs α, direction of quote moves) rather than one exact number.
#
# ---
# ## 9. Optional: direct cross-check against OpenSpiel
#
# OpenSpiel couldn't be installed in the environment that generated this notebook (no network), so the cell below skips itself. Run `pip install open_spiel` locally and re-run it: it loads our CFR average policy into OpenSpiel's Kuhn game and has *OpenSpiel's* evaluator score it. The two numbers should agree to ~10⁻¹².

# %%
try:
    import pyspiel
    from open_spiel.python import policy as os_policy
    from open_spiel.python.algorithms import exploitability as os_exploitability

    os_game = pyspiel.load_game("kuhn_poker")
    tab = os_policy.TabularPolicy(os_game)

    def fill(state):
        if state.is_terminal(): return
        if state.is_chance_node():
            for a, _ in state.chance_outcomes(): fill(state.child(a))
            return
        p = state.current_player()
        h = state.history()                      # [card0, card1, actions...], 0 = pass, 1 = bet
        key = CARD_NAMES[h[p]] + "|" + "".join("p" if a == 0 else "b" for a in h[2:])
        tab.policy_for_key(state.information_state_string(p))[:] = avg[key]
        for a in state.legal_actions(): fill(state.child(a))

    fill(os_game.new_initial_state())
    print("OpenSpiel exploitability of our policy:", os_exploitability.exploitability(os_game, tab))
    print("our exploitability                    :", exploitability(game, avg))
except ImportError:
    print("OpenSpiel not installed: skipping. (pip install open_spiel, then re-run this cell)")

# %% [markdown]
# ---
# ## 10. E1 Part 1 scorecard

# %%
import subprocess
tests = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests"], capture_output=True, text=True, cwd="..")
print(tests.stdout.strip().splitlines()[-1])

final_sim, final_alt = log_sim.iloc[-1], log_alt.iloc[-1]
at10k_sim, at10k_alt = at(log_sim, 10_000), at(log_alt, 10_000)
checks = [
    ("Unit tests: zero-sum, chance probs, infoset keys, BR", "all pass", tests.stdout.strip().splitlines()[-1], tests.returncode == 0),
    ("Infoset keys never contain the opponent's card", "12 infosets × 2 histories", f"{len(df_info)} × {set(df_info['# histories'])}", len(df_info) == 12),
    ("Exploitability(uniform) = 11/24 (OpenSpiel's value)", "0.458333", f"{exploitability(game, uni):.6f}",
     abs(exploitability(game, uni) - 11/24) < 1e-12),
    ("Exact Nash has exploitability 0", "0", f"{sum(right)/2:.1e}", abs(sum(right)) < 1e-12),
    ("Value of σ̄ → −1/18 (alternating, 30k)", "−0.055556 ± 1e-3", f"{final_alt.value_p0_avg:+.6f}",
     abs(final_alt.value_p0_avg - GAME_VALUE_P0) < 1e-3),
    ("Exploitability < 1e-3 by 10k (alternating)", "< 1e-3", f"{at10k_alt.exploitability_avg:.1e}", at10k_alt.exploitability_avg < 1e-3),
    ("Exploitability < 1e-3 by 10k (simultaneous)", "< 1e-3", f"{at10k_sim.exploitability_avg:.1e}", at10k_sim.exploitability_avg < 1e-3),
    ("Strategy matches closed-form family", "max diff < 1e-2", f"{max(abs(a - b) for _, a, b in rows):.1e}",
     max(abs(a - b) for _, a, b in rows) < 1e-2),
]
pd.DataFrame([(c, tgt, res, "✅ pass" if ok else "❌ miss") for c, tgt, res, ok in checks],
             columns=["check", "target", "result", "status"])

# %% [markdown]
# **Verdict:** the solver and the evaluator are correct. The one ❌ is a speed target, not a correctness failure: simultaneous vanilla CFR is just slow (still ~1.3×10⁻³ after 30k iterations). From here on, **alternating updates are our default**.
#
# ### What you should now be able to say in an interview
# - *"CFR runs regret matching at every information set on counterfactual values, i.e. values weighted by the opponent's and chance's reach probabilities. Local regret bounds sum to a global one, so average regret goes to zero, and in two-player zero-sum games that makes the average strategy an ε-Nash equilibrium."*
# - *"Only the average converges; the current strategy cycles."*
# - *"I measure exploitability with an exact best response computed per information set, not per history, otherwise the responder sees hidden information and overstates it."*
#
# ### Questions for you (think before opening the answers)
# <details><summary><b>Q1.</b> In CFR, regrets are weighted by π₋ᵢ and the average strategy by πᵢ. What goes wrong if you swap them?</summary>
#
# Weighting regrets by your own reach: infosets you rarely visit get almost no regret signal, so they barely learn, and the local-to-global regret bound no longer holds. Weighting the average by π₋ᵢ: the "average" no longer corresponds to mixing your T whole strategies, so the folk-theorem argument breaks and σ̄ converges to something that isn't Nash (typically exploitability plateaus above 0, the silent-bug signature).
# </details>
#
# <details><summary><b>Q2.</b> In the MM game v1, write the MM's infoset key at round 2. What must never appear in it?</summary>
#
# Something like `"MM|q:(4,6)|o:B"`: its own round-1 quote and the round-1 outcome (buy / sell / pass). It must never include V or the trader's type (informed vs noise), and it can't include a noise trader's valuation w either. Everything the MM conditions on must be public.
# </details>
#
# <details><summary><b>Q3.</b> Why does Kuhn have a whole family of equilibria, but zero-sum theory still says "the" game value?</summary>
#
# The minimax theorem says every equilibrium of a two-player zero-sum game has the same value and equilibria are interchangeable. Uniqueness of the *strategy* isn't guaranteed: P0 can trade off bluffing with J (α) against slow-playing K (3α) and P1 can't tell the difference in EV, so a whole line of strategies is optimal.
# </details>
#
# <details><summary><b>Q4 (design).</b> Using the indifference principle, predict what happens to the informed trader's round-1 trading in v1 as the number of rounds T grows.</summary>
#
# Trading on the signal in round 1 reveals V, and the MM then moves quotes against the trader in all later rounds. More remaining rounds = more future profit at stake = higher cost of revealing. So the informed trader should hold back or disguise more in round 1 as T grows: exactly the E5 hypothesis, "bluffs more as T grows".
# </details>
#
# ---
# **Next: E1 Part 2, Leduc poker.** Two suits × three ranks, two betting rounds and a public card. ~900 infosets instead of 12, so it's where sloppy infoset keys and slow pure-Python recursion start to hurt. Same solver, same evaluator, no changes, which is the point of the Game interface.
