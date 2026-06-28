"""
САМОУЛУЧШАЮЩАЯСЯ ПЕТЛЯ:
  ПАМЯТЬ (что уже провалилось) -> LLM-АГЕНТ (учится, предлагает НОВОЕ)
      -> ФАЛЬСИФИКАТОР -> ПАМЯТЬ (запоминает новые вердикты)

Отличие от прошлого: агент видит свой прошлый опыт и не ходит по кругу.
"""
import pandas as pd

from llm_generator import generate
from dsl import compile_signal, describe
from backtest import strategy_returns, sharpe
import memory

MIN_SHARPE = 0.5

def memory_summary(conn, limit=15):
    """Превращает память в короткий текст для агента."""
    rows = memory.all_experiments(conn)
    if not rows:
        return None
    lines = []
    for feature, op, thr, is_s, oos_s, surv in rows[:limit]:
        tag = "ВЫЖИЛА" if surv else "провал"
        lines.append(f"- {feature} {op} {thr}: is={is_s}, oos={oos_s} ({tag})")
    return "\n".join(lines)

def run(n=5):
    df = pd.read_csv("data/btc_features.csv", parse_dates=["date"])
    split = int(len(df) * 0.70)

    conn = memory.connect()
    note = memory_summary(conn)
    print(f"В памяти уже {memory.stats(conn)['total']} гипотез. Показываю их агенту.\n")

    print("Шаг 1: агент учится на памяти и предлагает НОВОЕ...")
    hyps = generate(n, memory_note=note)

    print("\nШаг 2: проверяем новые идеи\n" + "=" * 60)
    novel, survived_count = 0, 0
    for i, h in enumerate(hyps, 1):
        signal = {"feature": h.feature, "op": h.op, "threshold": h.threshold}
        print(f"\n{i}. {h.rationale}")
        print(f"   {describe(signal)}")

        if memory.get_verdict(conn, signal):
            print("   [уже в памяти] — агент всё ещё повторился, пропускаем")
            continue

        novel += 1
        pos = compile_signal(signal, df)
        ret = strategy_returns(pos, df["return_1d"])
        is_sharpe  = round(sharpe(ret.iloc[:split]), 2)
        oos_sharpe = round(sharpe(ret.iloc[split:]), 2)
        survived = (is_sharpe > MIN_SHARPE) and (oos_sharpe > MIN_SHARPE)
        memory.record(conn, signal, is_sharpe, oos_sharpe, survived)

        verdict = "ВЫЖИЛА" if survived else "ложная альфа"
        print(f"   НОВАЯ идея! проверка: is={is_sharpe} oos={oos_sharpe} -> {verdict}")
        if survived:
            survived_count += 1

    print("\n" + "=" * 60)
    print(f"Новых (не из памяти) идей: {novel} из {len(hyps)}")
    print(f"Из них выжило: {survived_count}")
    print(f"Всего в памяти теперь: {memory.stats(conn)['total']}")
    conn.close()

if __name__ == "__main__":
    run(5)
