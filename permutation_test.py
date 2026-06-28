"""
PERMUTATION TEST (тест на перестановках).
Вопрос: 3 выживших — это реальный сигнал или везение от множества попыток?

Метод: перемешиваем доходности (ломаем связь "сигнал -> будущая доходность",
оставляя только шум) и прогоняем тот же поиск. Если на ШУМЕ выживает столько же —
наши 3 это случайность. Если на шуме выживает ~0 — наши 3, возможно, настоящие.

Перемешиваем ОТДЕЛЬНО внутри выборки и вне её, чтобы сохранить характер каждого
периода (бычий / обвал), но сломать тайминг сигнала.
"""
import itertools
import numpy as np
import pandas as pd

from dsl import compile_signal
from combinations import all_conditions, MIN_SHARPE, MIN_FRAC, MAX_FRAC

N_PERM = 30          # сколько раз перемешать
DAYS = 365

def sharpe_np(x):
    """Sharpe на numpy-массиве (как в backtest.py, но без pandas)."""
    if len(x) < 2 or x.std() == 0:
        return 0.0
    return (x.mean() / x.std()) * np.sqrt(DAYS)

def count_survivors(positions, ret, split):
    """Сколько стратегий выжило (is>0.5 и oos>0.5) на данном векторе доходностей."""
    n = 0
    for pos in positions:
        lagged = np.empty_like(ret)          # позиция вчера зарабатывает доходность сегодня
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

    # те же пары, что в combinations.py, с тем же фильтром частоты
    conds = all_conditions()
    pairs = [(a, b) for a, b in itertools.combinations(conds, 2)
             if a["feature"] != b["feature"]]

    positions = []
    for a, b in pairs:
        pos = compile_signal({"all": [a, b]}, df).to_numpy()
        frac = pos.mean()
        if MIN_FRAC <= frac <= MAX_FRAC:
            positions.append(pos.astype(float))
    print(f"Стратегий в поиске: {len(positions)}\n")

    # --- сколько выжило на РЕАЛЬНЫХ данных ---
    real = count_survivors(positions, ret, split)
    print(f"Выжило на РЕАЛЬНЫХ данных: {real}\n")

    # --- сколько выживает на ШУМЕ (перемешанные доходности) ---
    rng = np.random.default_rng(42)
    null_counts = []
    for k in range(N_PERM):
        shuffled = ret.copy()
        shuffled[:split] = rng.permutation(ret[:split])   # мешаем внутри выборки
        shuffled[split:] = rng.permutation(ret[split:])   # и отдельно вне её
        null_counts.append(count_survivors(positions, shuffled, split))

    null = np.array(null_counts)
    # p-value: как часто шум даёт не меньше, чем реальные данные
    p_value = (1 + np.sum(null >= real)) / (1 + N_PERM)

    print(f"Выжившие на шуме за {N_PERM} прогонов: среднее={null.mean():.1f}, "
          f"максимум={null.max()}, разброс={null.min()}–{null.max()}")
    print(f"p-value: {p_value:.3f}\n")

    print("=" * 60)
    if p_value < 0.05:
        print("Шум почти никогда не даёт столько выживших -> сигнал, возможно, РЕАЛЬНЫЙ.")
    else:
        print("Шум даёт примерно столько же выживших -> наши 'находки' это ВЕЗЕНИЕ.")
    print("=" * 60)

if __name__ == "__main__":
    main()
