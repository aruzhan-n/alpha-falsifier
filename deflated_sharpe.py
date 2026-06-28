"""
DEFLATED SHARPE RATIO (Bailey & Lopez de Prado).
Поправка на multiple testing: когда проверяешь N стратегий, лучший Sharpe
частично объясняется удачей. Считаем планку удачи и проверяем, бьёт ли её
лучшая стратегия УБЕДИТЕЛЬНО.
"""
import numpy as np
import pandas as pd
from scipy.stats import norm, skew, kurtosis

import memory
from dsl import compile_signal, describe
from backtest import strategy_returns

GAMMA = 0.5772156649        # постоянная Эйлера-Маскерони (в формуле ожидаемого максимума)
DAYS = 365                  # для перевода годового Sharpe в дневной

def expected_max_sharpe(n_trials, sr_variance):
    """
    'Планка удачи': какой Sharpe ожидать у ЛУЧШЕЙ из n стратегий,
    если на самом деле все они пустышки (теорема о ложной стратегии).
    """
    a = (1 - GAMMA) * norm.ppf(1 - 1.0 / n_trials)
    b = GAMMA       * norm.ppf(1 - 1.0 / (n_trials * np.e))
    return np.sqrt(sr_variance) * (a + b)

def main():
    conn = memory.connect()
    rows = memory.all_experiments(conn)   # feature, op, threshold, is_sharpe, oos_sharpe, survived
    conn.close()

    is_sharpes = np.array([r[3] for r in rows], dtype=float)   # годовые Sharpe в выборке
    N = len(is_sharpes)
    best_i = int(np.argmax(is_sharpes))
    best = rows[best_i]
    best_sr = is_sharpes[best_i]

    # планка удачи (в годовых единицах — сравнима с нашими Sharpe)
    var_sr = is_sharpes.var(ddof=1)
    luck_bar = expected_max_sharpe(N, var_sr)

    print(f"Проверено стратегий:            {N}")
    print(f"Лучший Sharpe в выборке:        {best_sr:.2f}   ({describe({'feature':best[0],'op':best[1],'threshold':best[2]})})")
    print(f"Планка чистой удачи (E[max]):   {luck_bar:.2f}   <- столько дал бы лучший из {N} ПУСТЫШЕК")
    print()

    # --- Deflated Sharpe Ratio: вероятность, что лучший реально бьёт планку удачи ---
    # нужны асимметрия/эксцесс и длина ряда доходностей лучшей стратегии
    df = pd.read_csv("data/btc_features.csv", parse_dates=["date"])
    split = int(len(df) * 0.70)
    signal = {"feature": best[0], "op": best[1], "threshold": best[2]}
    ret = strategy_returns(compile_signal(signal, df), df["return_1d"]).iloc[:split].dropna()
    T = len(ret)
    sk = skew(ret)
    ku = kurtosis(ret, fisher=False)     # обычный эксцесс (у нормального = 3)

    # формула работает в ДНЕВНЫХ единицах -> делим годовые Sharpe на sqrt(365)
    sr_d   = best_sr  / np.sqrt(DAYS)
    bar_d  = luck_bar / np.sqrt(DAYS)
    num = (sr_d - bar_d) * np.sqrt(T - 1)
    den = np.sqrt(1 - sk * sr_d + ((ku - 1) / 4) * sr_d**2)
    dsr = norm.cdf(num / den)

    print(f"Deflated Sharpe Ratio:          {dsr:.1%}")
    print(f"Порог доверия:                  95%")
    print()
    if dsr > 0.95:
        print("Вывод: лучшая стратегия УБЕДИТЕЛЬНО бьёт удачу. Стоит изучить дальше.")
    else:
        print("Вывод: лучшая стратегия НЕ бьёт удачу убедительно (нужно >95%).")
        print("То есть даже лучший результат — в пределах того, что даёт везение при таком числе попыток.")

if __name__ == "__main__":
    main()
