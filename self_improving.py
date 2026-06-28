"""
SELF-IMPROVING LOOP:
  MEMORY (what has already failed) -> LLM AGENT (learns, proposes something NEW)
      -> FALSIFIER -> MEMORY (records the new verdicts)

The difference from before: the agent sees its own past experience and doesn't go in circles.
"""
import pandas as pd

from llm_generator import generate
from dsl import compile_signal, describe
from backtest import strategy_returns, sharpe
import memory

MIN_SHARPE = 0.5

def memory_summary(conn, limit=15):
    """Turns the memory into a short text for the agent."""
    rows = memory.all_experiments(conn)
    if not rows:
        return None
    lines = []
    for feature, op, thr, is_s, oos_s, surv in rows[:limit]:
        tag = "SURVIVED" if surv else "failed"
        lines.append(f"- {feature} {op} {thr}: is={is_s}, oos={oos_s} ({tag})")
    return "\n".join(lines)

def run(n=5):
    df = pd.read_csv("data/btc_features.csv", parse_dates=["date"])
    split = int(len(df) * 0.70)

    conn = memory.connect()
    note = memory_summary(conn)
    print(f"Memory already has {memory.stats(conn)['total']} hypotheses. Showing them to the agent.\n")

    print("Step 1: the agent learns from memory and proposes something NEW...")
    hyps = generate(n, memory_note=note)

    print("\nStep 2: testing the new ideas\n" + "=" * 60)
    novel, survived_count = 0, 0
    for i, h in enumerate(hyps, 1):
        signal = {"feature": h.feature, "op": h.op, "threshold": h.threshold}
        print(f"\n{i}. {h.rationale}")
        print(f"   {describe(signal)}")

        if memory.get_verdict(conn, signal):
            print("   [already in memory] — the agent repeated itself again, skipping")
            continue

        novel += 1
        pos = compile_signal(signal, df)
        ret = strategy_returns(pos, df["return_1d"])
        is_sharpe  = round(sharpe(ret.iloc[:split]), 2)
        oos_sharpe = round(sharpe(ret.iloc[split:]), 2)
        survived = (is_sharpe > MIN_SHARPE) and (oos_sharpe > MIN_SHARPE)
        memory.record(conn, signal, is_sharpe, oos_sharpe, survived)

        verdict = "SURVIVED" if survived else "false alpha"
        print(f"   NEW idea! test: is={is_sharpe} oos={oos_sharpe} -> {verdict}")
        if survived:
            survived_count += 1

    print("\n" + "=" * 60)
    print(f"New (not from memory) ideas: {novel} out of {len(hyps)}")
    print(f"Of those, survived: {survived_count}")
    print(f"Total in memory now: {memory.stats(conn)['total']}")
    conn.close()

if __name__ == "__main__":
    run(5)
