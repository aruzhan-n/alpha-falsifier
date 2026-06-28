"""
DEFLATED SHARPE RATIO (Bailey & Lopez de Prado).
A correction for multiple testing: when you test N strategies, the best Sharpe
is partly explained by luck. We compute the luck bar and check whether the
best strategy beats it CONVINCINGLY.
"""
import numpy as np
import pandas as pd
from scipy.stats import norm, skew, kurtosis

import memory
from dsl import compile_signal, describe
from backtest import strategy_returns

GAMMA = 0.5772156649        # Euler-Mascheroni constant (in the expected-maximum formula)
DAYS = 365                  # to convert annual Sharpe to daily

def expected_max_sharpe(n_trials, sr_variance):
    """
    'Luck bar': the Sharpe to expect for the BEST of n strategies,
    if in reality all of them are duds (the false strategy theorem).
    """
    a = (1 - GAMMA) * norm.ppf(1 - 1.0 / n_trials)
    b = GAMMA       * norm.ppf(1 - 1.0 / (n_trials * np.e))
    return np.sqrt(sr_variance) * (a + b)

def main():
    conn = memory.connect()
    rows = memory.all_experiments(conn)   # feature, op, threshold, is_sharpe, oos_sharpe, survived
    conn.close()

    is_sharpes = np.array([r[3] for r in rows], dtype=float)   # annual in-sample Sharpe
    N = len(is_sharpes)
    best_i = int(np.argmax(is_sharpes))
    best = rows[best_i]
    best_sr = is_sharpes[best_i]

    # luck bar (in annual units — comparable to our Sharpe)
    var_sr = is_sharpes.var(ddof=1)
    luck_bar = expected_max_sharpe(N, var_sr)

    print(f"Strategies tested:              {N}")
    print(f"Best in-sample Sharpe:          {best_sr:.2f}   ({describe({'feature':best[0],'op':best[1],'threshold':best[2]})})")
    print(f"Pure-luck bar (E[max]):         {luck_bar:.2f}   <- this is what the best of {N} DUDS would give")
    print()

    # --- Deflated Sharpe Ratio: probability that the best really beats the luck bar ---
    # we need skewness/kurtosis and the length of the best strategy's return series
    df = pd.read_csv("data/btc_features.csv", parse_dates=["date"])
    split = int(len(df) * 0.70)
    signal = {"feature": best[0], "op": best[1], "threshold": best[2]}
    ret = strategy_returns(compile_signal(signal, df), df["return_1d"]).iloc[:split].dropna()
    T = len(ret)
    sk = skew(ret)
    ku = kurtosis(ret, fisher=False)     # regular kurtosis (3 for a normal distribution)

    # the formula works in DAILY units -> divide annual Sharpe by sqrt(365)
    sr_d   = best_sr  / np.sqrt(DAYS)
    bar_d  = luck_bar / np.sqrt(DAYS)
    num = (sr_d - bar_d) * np.sqrt(T - 1)
    den = np.sqrt(1 - sk * sr_d + ((ku - 1) / 4) * sr_d**2)
    dsr = norm.cdf(num / den)

    print(f"Deflated Sharpe Ratio:          {dsr:.1%}")
    print(f"Confidence threshold:           95%")
    print()
    if dsr > 0.95:
        print("Conclusion: the best strategy CONVINCINGLY beats luck. Worth studying further.")
    else:
        print("Conclusion: the best strategy does NOT beat luck convincingly (need >95%).")
        print("That is, even the best result is within what luck would give for this number of trials.")

if __name__ == "__main__":
    main()
