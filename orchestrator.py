"""
ORCHESTRATOR: loop generator -> MEMORY(check) -> experimenter -> falsifier -> MEMORY(write).

Falsifier (anti-overfitting): we split history by time —
  IN-SAMPLE  (first 70%): this is where the hypothesis is "discovered".
  OUT-SAMPLE (last 30%): data it has NOT seen.
True alpha works in both parts. Otherwise it is false.

Memory makes the system cumulative: already-tested hypotheses are not re-tested.
"""
import pandas as pd

from generator import generate_signals
from dsl import compile_signal, describe
from backtest import strategy_returns, sharpe, total_return
import memory

MIN_SHARPE = 0.5

def run():
    df = pd.read_csv("data/btc_features.csv", parse_dates=["date"])
    split = int(len(df) * 0.70)

    conn = memory.connect()
    before = memory.stats(conn)["total"]      # how much we already knew BEFORE the run

    bh = df["return_1d"]
    print(f"BTC 'buy and hold' benchmark: Sharpe={sharpe(bh):.2f}, total={total_return(bh):+.0%}")
    print(f"In memory at start: {before} hypotheses\n")

    signals = generate_signals()
    print(f"Generator produced {len(signals)} candidates.")

    tested_now, skipped = 0, 0
    for s in signals:
        # === MEMORY: already tested? ===
        if memory.already_tested(conn, s):
            skipped += 1
            continue

        # === EXPERIMENTER ===
        pos = compile_signal(s, df)
        ret = strategy_returns(pos, df["return_1d"])
        is_sharpe  = sharpe(ret.iloc[:split])
        oos_sharpe = sharpe(ret.iloc[split:])

        # === FALSIFIER ===
        survived = (is_sharpe > MIN_SHARPE) and (oos_sharpe > MIN_SHARPE)

        # === MEMORY: record the verdict ===
        memory.record(conn, s, is_sharpe, oos_sharpe, survived)
        tested_now += 1

    st = memory.stats(conn)
    print(f"\nNewly tested now: {tested_now}")
    print(f"Skipped (already in memory): {skipped}   <- the system does not go in circles")

    print("\n" + "=" * 55)
    print(f"Total hypotheses in memory:   {st['total']:>4}")
    print(f"Of those SURVIVED:            {st['survived']:>4}")
    print(f"Rejected (false):             {st['total'] - st['survived']:>4}")
    print("=" * 55)

    surv = memory.survivors(conn)
    if surv:
        print("\nSurviving strategies (from memory):")
        for feature, op, thr, is_s, oos_s in surv:
            sig = {"feature": feature, "op": op, "threshold": thr}
            print(f"  {describe(sig):55} | is={is_s}  oos={oos_s}")
    else:
        print("\nNo hypothesis survived. An honest and normal result.")

    conn.close()
    print(f"\nMemory saved: {memory.DB_PATH}")

if __name__ == "__main__":
    run()
