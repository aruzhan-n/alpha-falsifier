"""
График для питча: визуализирует всю память.
Каждая точка = гипотеза. Ось X = Sharpe в выборке, ось Y = Sharpe вне выборки.
Видно главное: почти все блестят на истории (X>0) и проваливаются вне её (Y<0).
"""
import sqlite3
import pandas as pd
import matplotlib.pyplot as plt

conn = sqlite3.connect("data/alpha_memory.db")
df = pd.read_sql_query("SELECT is_sharpe, oos_sharpe, survived FROM experiments", conn)
conn.close()

fig, ax = plt.subplots(figsize=(9, 7))

# точки: красные = убитые, зелёные = выжившие
killed = df[df["survived"] == 0]
alive  = df[df["survived"] == 1]
ax.scatter(killed["is_sharpe"], killed["oos_sharpe"], c="#c0392b", alpha=0.6,
           s=40, label=f"Ложная альфа ({len(killed)})")
ax.scatter(alive["is_sharpe"], alive["oos_sharpe"], c="#27ae60", alpha=0.9,
           s=80, label=f"Выжили ({len(alive)})")

# линии-ориентиры
ax.axhline(0, color="grey", lw=1)
ax.axvline(0.5, color="grey", lw=0.8, ls="--")
ax.axhline(0.5, color="grey", lw=0.8, ls="--")

# зона "настоящей альфы" (оба Sharpe > 0.5)
ax.axhspan(0.5, ax.get_ylim()[1], xmin=0, xmax=1, alpha=0.06, color="green")
ax.text(0.55, ax.get_ylim()[1]*0.9, "зона настоящей альфы\n(работает и там, и там)",
        fontsize=9, color="#27ae60")

ax.set_xlabel("Sharpe В выборке (где гипотезу 'нашли')")
ax.set_ylabel("Sharpe ВНЕ выборки (данные, которых не видели)")
ax.set_title(f"Фальсификация альфы: {len(df)} гипотез проверено, выжило {len(alive)}\n"
             "Большинство блестит на истории и проваливается на новых данных",
             fontsize=12)
ax.legend(loc="lower left")
fig.tight_layout()

out = "falsification.png"
fig.savefig(out, dpi=130)
print(f"График сохранён: {out}")
print(f"Точек всего: {len(df)} | убито: {len(killed)} | выжило: {len(alive)}")
