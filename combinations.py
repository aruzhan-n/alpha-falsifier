"""
LARGE RUN: combinations of two conditions (AND).
We look for selective signals that work both in-sample and out-of-sample.

Frequency filter: a strategy must be in the market between 5% and 70% of the time.
Otherwise it is either "almost never trades" (noise), or "almost always in the market"
(a disguised 'buy and hold', not a strategy).
"""
import itertools
import numpy as np
import pandas as pd

from dsl import compile_signal, describe
from backtest import strategy_returns, sharpe, total_return

MIN_SHARPE = 0.5
MIN_FRAC, MAX_FRAC = 0.05, 0.70     # allowed fraction of time in the market

# coarse grid of conditions (to keep the number of pairs reasonable)
GRID = {
    "return_1d":     np.round(np.linspace(-0.05, 0.05, 7), 4),
    "momentum_10":   np.round(np.linspace(-0.12, 0.12, 7), 4),
    "price_vs_ma30": np.round(np.linspace(-0.12, 0.12, 7), 4),
}
OPS = [">", "<"]

def all_conditions():
    conds = []
    for feature, thresholds in GRID.items():
        for op in OPS:
            for thr in thresholds:
                conds.append({"feature": feature, "op": op, "threshold": float(thr)})
    return conds

def run():
    df = pd.read_csv("data/btc_features.csv", parse_dates=["date"])
    split = int(len(df) * 0.70)

    bh = df["return_1d"]
    print(f"'Buy and hold' benchmark: Sharpe={sharpe(bh):.2f}, total={total_return(bh):+.0%}\n")

    conds = all_conditions()
    # pairs from DIFFERENT features (so the conditions don't contradict each other)
    pairs = [(a, b) for a, b in itertools.combinations(conds, 2)
             if a["feature"] != b["feature"]]
    print(f"Candidate pairs generated: {len(pairs)}\n")

    tested, profitable_is, survivors = 0, 0, []
    for a, b in pairs:
        signal = {"all": [a, b]}
        pos = compile_signal(signal, df)

        frac = pos.mean()                       # fraction of time in the market
        if not (MIN_FRAC <= frac <= MAX_FRAC):
            continue                            # filter out degenerate cases
        tested += 1

        ret = strategy_returns(pos, df["return_1d"])
        is_sharpe  = sharpe(ret.iloc[:split])
        oos_sharpe = sharpe(ret.iloc[split:])

        if is_sharpe > MIN_SHARPE:
            profitable_is += 1
        if is_sharpe > MIN_SHARPE and oos_sharpe > MIN_SHARPE:
            survivors.append((signal, is_sharpe, oos_sharpe, frac))

    print("=" * 60)
    print(f"Tested (after frequency filter):   {tested}")
    print(f"Profitable in-sample:              {profitable_is}")
    print(f"SURVIVED out-of-sample:            {len(survivors)}")
    print("=" * 60)

    if survivors:
        survivors.sort(key=lambda x: x[2], reverse=True)   # by oos Sharpe
        print("\nSurvivors (top 10 by out-of-sample Sharpe):")
        for signal, is_s, oos_s, frac in survivors[:10]:
            print(f"  is={is_s:.2f} oos={oos_s:.2f} in market {frac:.0%} | {describe(signal)}")
    else:
        print("\nNo pair survived.")

if __name__ == "__main__":
    run()
