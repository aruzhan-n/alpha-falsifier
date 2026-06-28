"""
Pitch chart: visualizes the entire memory.
Each point = a hypothesis. X axis = in-sample Sharpe, Y axis = out-of-sample Sharpe.
The key takeaway is clear: almost all shine on history (X>0) and fail out-of-sample (Y<0).
"""
import sqlite3
import pandas as pd
import matplotlib.pyplot as plt

conn = sqlite3.connect("data/alpha_memory.db")
df = pd.read_sql_query("SELECT is_sharpe, oos_sharpe, survived FROM experiments", conn)
conn.close()

fig, ax = plt.subplots(figsize=(9, 7))

# points: red = killed, green = survived
killed = df[df["survived"] == 0]
alive  = df[df["survived"] == 1]
ax.scatter(killed["is_sharpe"], killed["oos_sharpe"], c="#c0392b", alpha=0.6,
           s=40, label=f"False alpha ({len(killed)})")
ax.scatter(alive["is_sharpe"], alive["oos_sharpe"], c="#27ae60", alpha=0.9,
           s=80, label=f"Survived ({len(alive)})")

# reference lines
ax.axhline(0, color="grey", lw=1)
ax.axvline(0.5, color="grey", lw=0.8, ls="--")
ax.axhline(0.5, color="grey", lw=0.8, ls="--")

# "true alpha" zone (both Sharpe > 0.5)
ax.axhspan(0.5, ax.get_ylim()[1], xmin=0, xmax=1, alpha=0.06, color="green")
ax.text(0.55, ax.get_ylim()[1]*0.9, "true alpha zone\n(works in both)",
        fontsize=9, color="#27ae60")

ax.set_xlabel("IN-sample Sharpe (where the hypothesis was 'found')")
ax.set_ylabel("OUT-of-sample Sharpe (data never seen)")
ax.set_title(f"Alpha falsification: {len(df)} hypotheses tested, {len(alive)} survived\n"
             "Most shine on history and fail on new data",
             fontsize=12)
ax.legend(loc="lower left")
fig.tight_layout()

out = "falsification.png"
fig.savefig(out, dpi=130)
print(f"Chart saved: {out}")
print(f"Total points: {len(df)} | killed: {len(killed)} | survived: {len(alive)}")
