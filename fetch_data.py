"""
Step 2: download historical daily candles from Binance (public API, no key required).
Save to data/btc_daily.csv
"""
import time
import requests
import pandas as pd

# --- parameters: what and how we download ---
SYMBOL = "BTCUSDT"      # pair: bitcoin against the dollar (USDT stablecoin)
INTERVAL = "1d"         # timeframe: one candle = one day
LIMIT = 1000            # how many candles (max 1000 per request ~= 3 years of daily data)

URL = "https://api.binance.com/api/v3/klines"

def main():
    print(f"Downloading {LIMIT} candles for {SYMBOL} ({INTERVAL})...")
    params = {"symbol": SYMBOL, "interval": INTERVAL, "limit": LIMIT}
    resp = requests.get(URL, params=params, timeout=30)
    resp.raise_for_status()          # on a network/HTTP error we fail here with a clear message
    raw = resp.json()                # comes back as a list of lists

    # Binance returns 12 columns per candle. We only care about the first 6.
    cols = ["open_time", "open", "high", "low", "close", "volume",
            "close_time", "qav", "trades", "tbav", "tqav", "ignore"]
    df = pd.DataFrame(raw, columns=cols)

    # --- drop the incomplete (still-forming) candle ---
    # close_time = the candle's close moment in milliseconds.
    # If it is in the future relative to "now" -> the candle hasn't closed yet, discard it.
    df["close_time"] = df["close_time"].astype("int64")
    now_ms = int(time.time() * 1000)          # current time in milliseconds
    before = len(df)
    df = df[df["close_time"] < now_ms].copy()  # keep only closed candles
    dropped = before - len(df)
    if dropped:
        print(f"Dropped {dropped} incomplete candle (still forming)")

    # open_time arrives in milliseconds -> convert it into a normal date
    df["date"] = pd.to_datetime(df["open_time"], unit="ms")

    # keep only what we need and convert the strings into numbers
    df = df[["date", "open", "high", "low", "close", "volume"]].copy()
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = df[c].astype(float)

    df.to_csv("data/btc_daily.csv", index=False)
    print(f"Done: {len(df)} rows saved to data/btc_daily.csv")
    print(f"Period: from {df['date'].iloc[0].date()} to {df['date'].iloc[-1].date()}")
    print("\nFirst 3 rows:")
    print(df.head(3).to_string(index=False))

if __name__ == "__main__":
    main()
