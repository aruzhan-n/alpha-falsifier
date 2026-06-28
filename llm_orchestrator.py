"""
ПОЛНЫЙ АВТОНОМНЫЙ ЦИКЛ:
  LLM-АГЕНТ (придумывает гипотезы с логикой)
      -> ФАЛЬСИФИКАТОР (проверяет вне выборки)
      -> ПАМЯТЬ (помнит вердикты)

Здесь машина сама генерит ОСМЫСЛЕННЫЕ гипотезы и сама их отбраковывает.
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
    print(f"Бенчмарк 'купил и держи': Sharpe={sharpe(bh):.2f}, итог={total_return(bh):+.0%}\n")

    print("Шаг 1: LLM-агент придумывает гипотезы...")
    hyps = generate(n)

    conn = memory.connect()
    survived_count = 0

    print("Шаг 2: фальсификатор проверяет каждую\n" + "=" * 60)
    for i, h in enumerate(hyps, 1):
        signal = {"feature": h.feature, "op": h.op, "threshold": h.threshold}

        print(f"\n{i}. {h.rationale}")
        print(f"   {describe(signal)}")

        # уже знаем эту гипотезу?
        known = memory.get_verdict(conn, signal)
        if known:
            is_s, oos_s, surv = known
            tag = "ВЫЖИЛА" if surv else "ложная альфа"
            print(f"   [из памяти] is={is_s}  oos={oos_s}  ->  {tag}")
            if surv:
                survived_count += 1
            continue

        # === ФАЛЬСИФИКАТОР ===
        pos = compile_signal(signal, df)
        ret = strategy_returns(pos, df["return_1d"])
        is_sharpe  = round(sharpe(ret.iloc[:split]), 2)
        oos_sharpe = round(sharpe(ret.iloc[split:]), 2)
        survived = (is_sharpe > MIN_SHARPE) and (oos_sharpe > MIN_SHARPE)

        memory.record(conn, signal, is_sharpe, oos_sharpe, survived)

        verdict = "ВЫЖИЛА (настоящая альфа?)" if survived else "ложная альфа -> убита"
        print(f"   проверка:  is={is_sharpe}  oos={oos_sharpe}  ->  {verdict}")
        if survived:
            survived_count += 1

    print("\n" + "=" * 60)
    print(f"Из {len(hyps)} гипотез LLM выжило: {survived_count}")
    if survived_count == 0:
        print("Даже умные гипотезы Claude не прошли честную проверку — это нормально.")
    conn.close()

if __name__ == "__main__":
    run(5)
