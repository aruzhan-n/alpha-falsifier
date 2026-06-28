"""
Шаг 4: Strategy DSL + компилятор.

Сигнал описывается словарём (это и есть "язык"):
    {"feature": "price_vs_ma30", "op": ">", "threshold": 0.0}

compile_signal() превращает такой словарь в позицию на каждый день:
    1 = "в рынке" (купили), 0 = "вне рынка" (в кэше).
"""
import operator
import pandas as pd

# --- словарь операторов: строка -> настоящая функция сравнения ---
# operator.gt(a, b) это то же самое, что a > b. Просто в виде функции.
OPS = {
    ">":  operator.gt,
    "<":  operator.lt,
    ">=": operator.ge,
    "<=": operator.le,
}

def _condition(cond, df):
    """Одно условие {feature, op, threshold} -> колонка True/False на каждый день."""
    feature, op, threshold = cond["feature"], cond["op"], cond["threshold"]
    if feature not in df.columns:
        raise ValueError(f"Нет такого признака: {feature}. Есть: {list(df.columns)}")
    if op not in OPS:
        raise ValueError(f"Неизвестный оператор: {op}. Есть: {list(OPS)}")
    return OPS[op](df[feature], threshold)

def compile_signal(signal, df):
    """
    Берёт сигнал (словарь) и таблицу с признаками.
    Возвращает колонку позиций: 1 где условие выполнено, иначе 0.

    Сигнал бывает двух видов:
      - одиночный:  {"feature": ..., "op": ..., "threshold": ...}
      - составной:  {"all": [условие1, условие2, ...]}  -> все условия должны выполниться (И)
    """
    if "all" in signal:
        # составной: логическое И всех под-условий
        combined = None
        for cond in signal["all"]:
            this = _condition(cond, df)
            combined = this if combined is None else (combined & this)
    else:
        combined = _condition(signal, df)

    # True/False -> 1/0. Это и есть позиция: быть в рынке или нет.
    return combined.astype(int)

def describe(signal):
    """Превращает сигнал обратно в человеческую фразу (для отчётов)."""
    if "all" in signal:
        parts = [f"{c['feature']} {c['op']} {c['threshold']}" for c in signal["all"]]
        return "Покупать, когда " + " И ".join(parts)
    return f"Покупать, когда {signal['feature']} {signal['op']} {signal['threshold']}"

def main():
    df = pd.read_csv("data/btc_features.csv", parse_dates=["date"])

    # пример одного сигнала
    signal = {"feature": "price_vs_ma30", "op": ">", "threshold": 0.0}

    print("Сигнал:", signal)
    print("Смысл :", describe(signal))

    df["position"] = compile_signal(signal, df)

    # сколько дней мы были бы "в рынке"
    in_market = df["position"].sum()
    total = df["position"].notna().sum()
    print(f"\nВ рынке {in_market} дней из {total} ({in_market/total:.0%} времени)")

    # покажем кусочек: где сигнал переключается
    print("\n--- пример: последние 8 дней ---")
    out = df[["date", "close", "price_vs_ma30", "position"]].tail(8).copy()
    out[["close", "price_vs_ma30"]] = out[["close", "price_vs_ma30"]].round(4)
    print(out.to_string(index=False))

if __name__ == "__main__":
    main()
