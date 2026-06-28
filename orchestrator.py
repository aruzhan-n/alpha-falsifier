"""
ОРКЕСТРАТОР: петля генератор -> ПАМЯТЬ(проверка) -> экспериментатор -> фальсификатор -> ПАМЯТЬ(запись).

Фальсификатор (анти-переобучение): делим историю по времени —
  IN-SAMPLE  (первые 70%): тут гипотезу "находят".
  OUT-SAMPLE (последние 30%): данные, которых она НЕ видела.
Настоящая альфа работает в обеих частях. Иначе — ложная.

Память делает систему накопительной: уже проверенные гипотезы не тестируются заново.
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
    before = memory.stats(conn)["total"]      # сколько уже знали ДО запуска

    bh = df["return_1d"]
    print(f"Бенчмарк 'купил и держи' BTC: Sharpe={sharpe(bh):.2f}, итог={total_return(bh):+.0%}")
    print(f"В памяти на старте: {before} гипотез\n")

    signals = generate_signals()
    print(f"Генератор выдал {len(signals)} кандидатов.")

    tested_now, skipped = 0, 0
    for s in signals:
        # === ПАМЯТЬ: уже проверяли? ===
        if memory.already_tested(conn, s):
            skipped += 1
            continue

        # === ЭКСПЕРИМЕНТАТОР ===
        pos = compile_signal(s, df)
        ret = strategy_returns(pos, df["return_1d"])
        is_sharpe  = sharpe(ret.iloc[:split])
        oos_sharpe = sharpe(ret.iloc[split:])

        # === ФАЛЬСИФИКАТОР ===
        survived = (is_sharpe > MIN_SHARPE) and (oos_sharpe > MIN_SHARPE)

        # === ПАМЯТЬ: записать вердикт ===
        memory.record(conn, s, is_sharpe, oos_sharpe, survived)
        tested_now += 1

    st = memory.stats(conn)
    print(f"\nНовых проверено сейчас: {tested_now}")
    print(f"Пропущено (уже в памяти): {skipped}   <- система не ходит по кругу")

    print("\n" + "=" * 55)
    print(f"Всего в памяти гипотез:   {st['total']:>4}")
    print(f"Из них ВЫЖИЛО:            {st['survived']:>4}")
    print(f"Отбраковано (ложь):       {st['total'] - st['survived']:>4}")
    print("=" * 55)

    surv = memory.survivors(conn)
    if surv:
        print("\nВыжившие стратегии (из памяти):")
        for feature, op, thr, is_s, oos_s in surv:
            sig = {"feature": feature, "op": op, "threshold": thr}
            print(f"  {describe(sig):55} | is={is_s}  oos={oos_s}")
    else:
        print("\nНи одна гипотеза не выжила. Честный и нормальный результат.")

    conn.close()
    print(f"\nПамять сохранена: {memory.DB_PATH}")

if __name__ == "__main__":
    run()
