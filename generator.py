"""
GENERATOR AGENT.
Enumerates features x operators x thresholds and outputs a list of signal dicts.
This replaces "writing strategies by hand": the human defines the SPACE of ideas,
and the machine enumerates every variant inside it.
"""
import numpy as np

# for each feature — a reasonable range of thresholds (where it makes sense to search)
FEATURE_GRID = {
    "return_1d":     np.round(np.linspace(-0.06, 0.06, 13), 4),   # daily return
    "momentum_10":   np.round(np.linspace(-0.15, 0.15, 13), 4),   # 10-day momentum
    "price_vs_ma30": np.round(np.linspace(-0.15, 0.15, 13), 4),   # price vs moving average
}
OPS = [">", "<"]

def generate_signals():
    """Returns a list of all signal dicts in the defined space."""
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
    print(f"Signals generated: {len(sigs)}")
    print("First 3:", sigs[:3])
