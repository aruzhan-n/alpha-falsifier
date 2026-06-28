"""
Step 4: Strategy DSL + compiler.

A signal is described by a dict (this is the "language"):
    {"feature": "price_vs_ma30", "op": ">", "threshold": 0.0}

compile_signal() turns such a dict into a position for each day:
    1 = "in the market" (bought), 0 = "out of the market" (in cash).
"""
import operator
import pandas as pd

# --- operator dictionary: string -> the actual comparison function ---
# operator.gt(a, b) is the same as a > b. Just in function form.
OPS = {
    ">":  operator.gt,
    "<":  operator.lt,
    ">=": operator.ge,
    "<=": operator.le,
}

def _condition(cond, df):
    """A single condition {feature, op, threshold} -> a True/False column for each day."""
    feature, op, threshold = cond["feature"], cond["op"], cond["threshold"]
    if feature not in df.columns:
        raise ValueError(f"No such feature: {feature}. Available: {list(df.columns)}")
    if op not in OPS:
        raise ValueError(f"Unknown operator: {op}. Available: {list(OPS)}")
    return OPS[op](df[feature], threshold)

def compile_signal(signal, df):
    """
    Takes a signal (dict) and a table of features.
    Returns a column of positions: 1 where the condition holds, otherwise 0.

    A signal comes in two kinds:
      - single:    {"feature": ..., "op": ..., "threshold": ...}
      - composite: {"all": [condition1, condition2, ...]}  -> all conditions must hold (AND)
    """
    if "all" in signal:
        # composite: logical AND of all sub-conditions
        combined = None
        for cond in signal["all"]:
            this = _condition(cond, df)
            combined = this if combined is None else (combined & this)
    else:
        combined = _condition(signal, df)

    # True/False -> 1/0. This is the position: whether to be in the market or not.
    return combined.astype(int)

def describe(signal):
    """Turns a signal back into a human-readable phrase (for reports)."""
    if "all" in signal:
        parts = [f"{c['feature']} {c['op']} {c['threshold']}" for c in signal["all"]]
        return "Buy when " + " AND ".join(parts)
    return f"Buy when {signal['feature']} {signal['op']} {signal['threshold']}"

def main():
    df = pd.read_csv("data/btc_features.csv", parse_dates=["date"])

    # example of a single signal
    signal = {"feature": "price_vs_ma30", "op": ">", "threshold": 0.0}

    print("Signal:", signal)
    print("Meaning:", describe(signal))

    df["position"] = compile_signal(signal, df)

    # how many days we would have been "in the market"
    in_market = df["position"].sum()
    total = df["position"].notna().sum()
    print(f"\nIn the market {in_market} days out of {total} ({in_market/total:.0%} of the time)")

    # show a snippet: where the signal toggles
    print("\n--- example: last 8 days ---")
    out = df[["date", "close", "price_vs_ma30", "position"]].tail(8).copy()
    out[["close", "price_vs_ma30"]] = out[["close", "price_vs_ma30"]].round(4)
    print(out.to_string(index=False))

if __name__ == "__main__":
    main()
