"""
БОЛЬШОЙ ПРОГОН: комбинации из двух условий (И).
Ищем избирательные сигналы, которые работают и в выборке, и вне её.

Фильтр частоты: стратегия должна быть в рынке от 5% до 70% времени.
Иначе это либо "почти никогда не торгует" (шум), либо "почти всегда в рынке"
(замаскированный 'купи и держи', а не стратегия).
"""
import itertools
import numpy as np
import pandas as pd

from dsl import compile_signal, describe
from backtest import strategy_returns, sharpe, total_return

MIN_SHARPE = 0.5
MIN_FRAC, MAX_FRAC = 0.05, 0.70     # допустимая доля времени в рынке

# грубая сетка условий (чтобы число пар было разумным)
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
    print(f"Бенчмарк 'купил и держи': Sharpe={sharpe(bh):.2f}, итог={total_return(bh):+.0%}\n")

    conds = all_conditions()
    # пары из РАЗНЫХ признаков (чтобы условия не противоречили друг другу)
    pairs = [(a, b) for a, b in itertools.combinations(conds, 2)
             if a["feature"] != b["feature"]]
    print(f"Сгенерировано пар-кандидатов: {len(pairs)}\n")

    tested, profitable_is, survivors = 0, 0, []
    for a, b in pairs:
        signal = {"all": [a, b]}
        pos = compile_signal(signal, df)

        frac = pos.mean()                       # доля времени в рынке
        if not (MIN_FRAC <= frac <= MAX_FRAC):
            continue                            # отсеиваем вырожденные
        tested += 1

        ret = strategy_returns(pos, df["return_1d"])
        is_sharpe  = sharpe(ret.iloc[:split])
        oos_sharpe = sharpe(ret.iloc[split:])

        if is_sharpe > MIN_SHARPE:
            profitable_is += 1
        if is_sharpe > MIN_SHARPE and oos_sharpe > MIN_SHARPE:
            survivors.append((signal, is_sharpe, oos_sharpe, frac))

    print("=" * 60)
    print(f"Проверено (после фильтра частоты): {tested}")
    print(f"Прибыльных в выборке:              {profitable_is}")
    print(f"ВЫЖИЛИ вне выборки:                {len(survivors)}")
    print("=" * 60)

    if survivors:
        survivors.sort(key=lambda x: x[2], reverse=True)   # по oos Sharpe
        print("\nВыжившие (топ-10 по Sharpe вне выборки):")
        for signal, is_s, oos_s, frac in survivors[:10]:
            print(f"  is={is_s:.2f} oos={oos_s:.2f} в рынке {frac:.0%} | {describe(signal)}")
    else:
        print("\nНи одна пара не выжила.")

if __name__ == "__main__":
    run()
