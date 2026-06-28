"""
FULL AUTONOMOUS LOOP:
  LLM AGENT (comes up with hypotheses backed by logic)
      -> FALSIFIER (tests them out of sample)
      -> MEMORY (remembers the verdicts)

Here the machine itself generates MEANINGFUL hypotheses and rejects them itself.
"""
import pandas as pd

from llm_generator import generate
from dsl import compile_signal, describe
from backtest import strategy_returns, sharpe, total_return
import memory

MIN_SHARPE = 0.5

def run(n=5):
    df = pd.read_csv("data/btc_features.csv", parse_dates=["date"])
    split = int(len(df) * 0.70)

    bh = df["return_1d"]
    print(f"Benchmark 'buy and hold': Sharpe={sharpe(bh):.2f}, result={total_return(bh):+.0%}\n")

    print("Step 1: the LLM agent comes up with hypotheses...")
    hyps = generate(n)

    conn = memory.connect()
    survived_count = 0

    print("Step 2: the falsifier tests each one\n" + "=" * 60)
    for i, h in enumerate(hyps, 1):
        signal = {"feature": h.feature, "op": h.op, "threshold": h.threshold}

        print(f"\n{i}. {h.rationale}")
        print(f"   {describe(signal)}")

        # do we already know this hypothesis?
        known = memory.get_verdict(conn, signal)
        if known:
            is_s, oos_s, surv = known
            tag = "SURVIVED" if surv else "false alpha"
            print(f"   [from memory] is={is_s}  oos={oos_s}  ->  {tag}")
            if surv:
                survived_count += 1
            continue

        # === FALSIFIER ===
        pos = compile_signal(signal, df)
        ret = strategy_returns(pos, df["return_1d"])
        is_sharpe  = round(sharpe(ret.iloc[:split]), 2)
        oos_sharpe = round(sharpe(ret.iloc[split:]), 2)
        survived = (is_sharpe > MIN_SHARPE) and (oos_sharpe > MIN_SHARPE)

        memory.record(conn, signal, is_sharpe, oos_sharpe, survived)

        verdict = "SURVIVED (real alpha?)" if survived else "false alpha -> killed"
        print(f"   test:  is={is_sharpe}  oos={oos_sharpe}  ->  {verdict}")
        if survived:
            survived_count += 1

    print("\n" + "=" * 60)
    print(f"Out of {len(hyps)} LLM hypotheses, survived: {survived_count}")
    if survived_count == 0:
        print("Even Claude's smart hypotheses did not pass an honest test — that's normal.")
    conn.close()

if __name__ == "__main__":
    run(5)
