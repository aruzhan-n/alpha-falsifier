"""
Step 3: compute features from price.
Read data/btc_daily.csv, add feature columns, save to data/btc_features.csv
"""
import pandas as pd

def add_features(df):
    """Takes a table of candles, returns the same table + new feature columns."""

    # 1) DAILY RETURN: by how many % close changed relative to yesterday's close.
    #    pct_change() itself computes (today - yesterday) / yesterday. The first row will be empty (no "yesterday").
    df["return_1d"] = df["close"].pct_change()

    # 2) MOVING AVERAGES: the average closing price over the last N days.
    #    rolling(N).mean() = an N-day "window" that slides across the table and computes the mean.
    df["ma_10"] = df["close"].rolling(10).mean()   # medium-term trend
    df["ma_30"] = df["close"].rolling(30).mean()   # longer trend

    # 3) 10-DAY MOMENTUM: by how many % the price changed over 10 days (not 1).
    #    pct_change(10) = (today - 10_days_ago) / 10_days_ago.
    df["momentum_10"] = df["close"].pct_change(10)

    # 4) Handy signal source: how far the price is above/below its average (in %).
    #    Positive -> price above the average (market is "hot"), negative -> below the average.
    df["price_vs_ma30"] = (df["close"] - df["ma_30"]) / df["ma_30"]

    return df

def main():
    df = pd.read_csv("data/btc_daily.csv", parse_dates=["date"])
    df = add_features(df)

    df.to_csv("data/btc_features.csv", index=False)
    print(f"Done: {len(df)} rows, features added.")
    print("\nColumns now:", list(df.columns))

    # Show the last 5 days with the new features (rounded for readability).
    cols = ["date", "close", "return_1d", "ma_10", "ma_30", "momentum_10", "price_vs_ma30"]
    num_cols = ["close", "return_1d", "ma_10", "ma_30", "momentum_10", "price_vs_ma30"]
    out = df[cols].tail().copy()
    out[num_cols] = out[num_cols].round(4)   # round only the numbers, leave the date untouched
    print("\n--- last 5 days ---")
    print(out.to_string(index=False))

if __name__ == "__main__":
    main()
