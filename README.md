# Alpha Falsifier

A small but complete **falsification-first** research system for systematic trading.
Its goal is not to find a profitable strategy — it is to **kill false alpha** (overfitting,
multiple-testing luck, non-robust signals) before anything reaches production.

> An LLM agent proposes economically-grounded hypotheses, learns from a memory of past
> failures to avoid re-exploring dead ends, and a falsification layer destroys signals
> that don't survive out-of-sample and multiple-testing scrutiny.

## Result

Across iterations the system generated and tested **82 hypotheses** about BTC/USDT daily
data. **Zero survived.** That is the point: most "alpha" is an illusion, and the system
is built to prove it before risking capital.

![Falsification chart](falsification.png)

Each point is one hypothesis: in-sample Sharpe (x) vs out-of-sample Sharpe (y). The cloud
collapses into the bottom-right — great on history, negative on unseen data. The green
"true alpha" zone (robust in both) is empty.

## Architecture

```
  LLM AGENT  ──→  FALSIFIER  ──→  ALPHA MEMORY  ──┐
  (proposes        (judges        (records          │
   hypotheses)      out-of-sample) verdicts)         │
       ▲                                             │
       └──────── memory feeds back: agent learns ────┘
                 from past failures, proposes new ideas
```

- **Strategy DSL + compiler** (`dsl.py`) — a signal is data (`{feature, op, threshold}`),
  compiled into positions. Machine-generable, so the search scales.
- **Generators** — blind grid search (`generator.py`) and an **LLM agent** (`llm_generator.py`)
  that reasons about market mechanisms and emits valid DSL signals via structured output.
- **Falsifier** — two independent lines of defense:
  - **Out-of-sample split** — a signal must work on data it was not selected on.
  - **Deflated Sharpe Ratio** (`deflated_sharpe.py`, Bailey & López de Prado) — corrects the
    best in-sample Sharpe for multiple testing. Best in-sample Sharpe 2.10 vs a luck bar of
    1.38; deflated confidence 84.6% < 95% → not credible.
- **Alpha memory** (`memory.py`) — a SQLite store that persists every verdict across runs,
  recognizes already-tested ideas, and feeds the failure history back to the agent so it
  stops repeating invalid hypotheses (`self_improving.py`).

## Run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
echo "ANTHROPIC_API_KEY=sk-ant-..." > .env      # for the LLM agent

python fetch_data.py        # download BTC daily candles (Binance, no key)
python features.py          # compute features
python orchestrator.py      # blind grid search -> falsifier -> memory
python self_improving.py    # LLM agent learns from memory, proposes new ideas
python deflated_sharpe.py   # multiple-testing correction
python chart.py             # generate falsification.png
```

## What this demonstrates

- Designing a **system, not a model**: a DSL, an evaluation framework, and a research loop.
- **Falsification-first evaluation**: out-of-sample robustness + deflated Sharpe, not backtest PnL.
- An **alpha memory** that prevents repeated exploration of invalid ideas.
- A **self-improving, agent-driven** research loop with a clear seam for swapping the
  hypothesis generator (grid → LLM → future).

## Honest limitations (next steps)

- Single-condition signals on 3 features — a deliberately small space. Combinations of
  conditions (compound DSL) are the natural next expansion.
- One asset, daily bars, no transaction costs or execution realism yet.
- The out-of-sample period is a single regime change (bull → drawdown); proper validation
  would use purged, embargoed, combinatorial cross-validation.

These are features of a teaching prototype, not hidden flaws — each is a documented place
the system would grow toward production.
