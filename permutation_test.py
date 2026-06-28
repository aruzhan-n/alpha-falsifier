"""
PERMUTATION TEST.
Question: are the 3 survivors a real signal or luck from many trials?

Method: we shuffle the returns (breaking the "signal -> future return" link,
leaving only noise) and run the same search. If the same number survives on NOISE,
our 3 are random. If ~0 survive on noise, our 3 may be real.

We shuffle SEPARATELY within in-sample and out-of-sample, to preserve the character of
each period (bull / crash) while breaking the signal's timing.
"""
import itertools
import numpy as np
import pandas as pd

from dsl import compile_signal
from combinations import all_conditions, MIN_SHARPE, MIN_FRAC, MAX_FRAC

N_PERM = 30          # how many times to shuffle
DAYS = 365

def sharpe_np(x):
    """Sharpe on a numpy array (same as in backtest.py, but without pandas)."""
    if len(x) < 2 or x.std() == 0:
        return 0.0
    return (x.mean() / x.std()) * np.sqrt(DAYS)

def count_survivors(positions, ret, split):
    """How many strategies survived (is>0.5 and oos>0.5) on a given return vector."""
    n = 0
    for pos in positions:
        lagged = np.empty_like(ret)          # yesterday's position earns today's return
        lagged[0] = 0.0
        lagged[1:] = pos[:-1]
        strat = lagged * ret
        if sharpe_np(strat[:split]) > MIN_SHARPE and sharpe_np(strat[split:]) > MIN_SHARPE:
            n += 1
    return n

def main():
    df = pd.read_csv("data/btc_features.csv", parse_dates=["date"])
    split = int(len(df) * 0.70)
    ret = df["return_1d"].fillna(0).to_numpy()

    # the same pairs as in combinations.py, with the same frequency filter
    conds = all_conditions()
    pairs = [(a, b) for a, b in itertools.combinations(conds, 2)
             if a["feature"] != b["feature"]]

    positions = []
    for a, b in pairs:
        pos = compile_signal({"all": [a, b]}, df).to_numpy()
        frac = pos.mean()
        if MIN_FRAC <= frac <= MAX_FRAC:
            positions.append(pos.astype(float))
    print(f"Strategies in the search: {len(positions)}\n")

    # --- how many survived on REAL data ---
    real = count_survivors(positions, ret, split)
    print(f"Survived on REAL data: {real}\n")

    # --- how many survive on NOISE (shuffled returns) ---
    rng = np.random.default_rng(42)
    null_counts = []
    for k in range(N_PERM):
        shuffled = ret.copy()
        shuffled[:split] = rng.permutation(ret[:split])   # shuffle within in-sample
        shuffled[split:] = rng.permutation(ret[split:])   # and separately out-of-sample
        null_counts.append(count_survivors(positions, shuffled, split))

    null = np.array(null_counts)
    # p-value: how often noise gives at least as many as the real data
    p_value = (1 + np.sum(null >= real)) / (1 + N_PERM)

    print(f"Survivors on noise over {N_PERM} runs: mean={null.mean():.1f}, "
          f"max={null.max()}, range={null.min()}–{null.max()}")
    print(f"p-value: {p_value:.3f}\n")

    print("=" * 60)
    if p_value < 0.05:
        print("Noise almost never produces this many survivors -> the signal may be REAL.")
    else:
        print("Noise produces roughly the same number of survivors -> our 'findings' are LUCK.")
    print("=" * 60)

if __name__ == "__main__":
    main()
