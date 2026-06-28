"""
АГЕНТ-ГЕНЕРАТОР.
Сам перебирает признаки x операторы x пороги и выдаёт список сигналов-словарей.
Это замена "писать стратегии руками": человек задаёт ПРОСТРАНСТВО идей,
машина перечисляет все варианты внутри него.
"""
import numpy as np

# для каждого признака — разумный диапазон порогов (где имеет смысл искать)
FEATURE_GRID = {
    "return_1d":     np.round(np.linspace(-0.06, 0.06, 13), 4),   # дневная доходность
    "momentum_10":   np.round(np.linspace(-0.15, 0.15, 13), 4),   # моментум за 10 дней
    "price_vs_ma30": np.round(np.linspace(-0.15, 0.15, 13), 4),   # цена против средней
}
OPS = [">", "<"]

def generate_signals():
    """Возвращает список всех сигналов-словарей в заданном пространстве."""
    signals = []
    for feature, thresholds in FEATURE_GRID.items():
        for op in OPS:
            for thr in thresholds:
                signals.append({
                    "feature": feature,
                    "op": op,
                    "threshold": float(thr),
                })
    return signals

if __name__ == "__main__":
    sigs = generate_signals()
    print(f"Сгенерировано сигналов: {len(sigs)}")
    print("Первые 3:", sigs[:3])
