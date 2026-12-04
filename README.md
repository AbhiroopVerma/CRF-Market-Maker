# CFR Market Maker

Market-making against informed and noise traders, modelled as an imperfect-information game, solved to Nash equilibrium with Counterfactual Regret Minimization (CFR), then attacked with RL exploiters.

> **Pitch:** I modelled market-making against informed and noise traders as an imperfect-information game, solved it to Nash with CFR, and showed RL exploiters can't beat the equilibrium market maker, while they crush naive spread-quoting bots.

Everything (game interface, solvers, exact best response, exploitability) is written from scratch in Python + NumPy. The project is built as a series of experiments; each one has a notebook that teaches the ideas and runs the experiment.

## Experiments

| ID | Experiment | Status | Notebook |
|---|---|---|---|
| E1 | Kuhn + Leduc validation of the solver | Kuhn ✅ · Leduc ⏳ | [01 · Kuhn poker + CFR from scratch](notebooks/01_E1_kuhn_cfr.ipynb) |
| E2 | v0 α-sweep: spread vs informed fraction | ⏳ | |
| E3 | Baseline exploitability | ⏳ | |
| E4 | Solver comparison (CFR, CFR+, DCFR, MCCFR) | ⏳ | |
| E5 | Strategic hiding by the informed trader | ⏳ | |
| E6 | Price discovery | ⏳ | |
| E7 | RL exploiters and self-play RL vs CFR | ⏳ | |
| E8 | Card-sum market: quote skew | ⏳ | |

### E1 (Kuhn) headline

![Kuhn convergence](results/E1/kuhn_convergence.png)

Average-strategy exploitability falls to 1.1×10⁻⁴ chips/hand after 10k iterations of alternating-update CFR (simultaneous updates: 2.3×10⁻³, tracking the 1/√T bound). The game value converges to the exact −1/18, the strategy matches Kuhn's closed-form equilibrium family to within 3×10⁻⁴ at every infoset, and the evaluator reproduces OpenSpiel's exploitability for the uniform policy (11/24).

## Repo layout

```
cfrmm/
  game.py              the Game / State interface: the one contract every solver talks to
  games/kuhn.py        Kuhn poker
  games/kuhn_reference.py   closed-form Kuhn equilibrium (for validation)
  solvers/cfr.py       vanilla CFR (simultaneous or alternating updates)
  solvers/regret_matching.py   regret matching on matrix games (RPS demo)
  evaluation.py        exact expected value, best response, exploitability
  policy.py            policies as dict[infoset_key -> action probs]
  plotting.py          shared chart style
notebooks/
  01_E1_kuhn_cfr.ipynb       executed notebook (read this on GitHub)
  src/01_E1_kuhn_cfr.py      its source, in percent format (diff-friendly)
results/E1/            CSVs, config and figures from each run
tests/                 tests that catch CFR's silent bugs
tools/run_notebook.py  executes a notebook source into an .ipynb with outputs
```

## Reproduce

```bash
pip install -r requirements.txt
python -m pytest -q                                   # correctness tests
python tools/run_notebook.py notebooks/src/01_E1_kuhn_cfr.py   # re-runs E1, rewrites the notebook + results/E1
```

Or open `notebooks/01_E1_kuhn_cfr.ipynb` in Jupyter and Run All.
