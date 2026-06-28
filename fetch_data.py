"""
Шаг 2: скачиваем исторические дневные свечи с Binance (публичный API, без ключа).
Сохраняем в data/btc_daily.csv
"""
import time
import requests
import pandas as pd

# --- параметры: что и как качаем ---
SYMBOL = "BTCUSDT"      # пара: биткоин к доллару (стейблкоин USDT)
INTERVAL = "1d"         # таймфрейм: одна свеча = один день
LIMIT = 1000            # сколько свечей (макс 1000 за запрос ~= 3 года дневных данных)

URL = "https://api.binance.com/api/v3/klines"

def main():
    print(f"Качаю {LIMIT} свечей {SYMBOL} ({INTERVAL})...")
    params = {"symbol": SYMBOL, "interval": INTERVAL, "limit": LIMIT}
    resp = requests.get(URL, params=params, timeout=30)
    resp.raise_for_status()          # если ошибка сети/HTTP — упадём здесь с понятным сообщением
    raw = resp.json()                # приходит список списков

    # Binance отдаёт 12 колонок на свечу. Нам важны первые 6.
    cols = ["open_time", "open", "high", "low", "close", "volume",
            "close_time", "qav", "trades", "tbav", "tqav", "ignore"]
    df = pd.DataFrame(raw, columns=cols)

    # --- отрезаем неполную (ещё формирующуюся) свечу ---
    # close_time = момент закрытия свечи в миллисекундах.
    # Если он в будущем относительно "сейчас" -> свеча ещё не закрылась, выкидываем.
    df["close_time"] = df["close_time"].astype("int64")
    now_ms = int(time.time() * 1000)          # текущее время в миллисекундах
    before = len(df)
    df = df[df["close_time"] < now_ms].copy()  # оставляем только закрытые свечи
    dropped = before - len(df)
    if dropped:
        print(f"Отрезал {dropped} неполную свечу (ещё формируется)")

    # open_time приходит в миллисекундах -> превращаем в нормальную дату
    df["date"] = pd.to_datetime(df["open_time"], unit="ms")

    # оставляем только нужное и переводим строки в числа
    df = df[["date", "open", "high", "low", "close", "volume"]].copy()
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = df[c].astype(float)

    df.to_csv("data/btc_daily.csv", index=False)
    print(f"Готово: {len(df)} строк сохранено в data/btc_daily.csv")
    print(f"Период: с {df['date'].iloc[0].date()} по {df['date'].iloc[-1].date()}")
    print("\nПервые 3 строки:")
    print(df.head(3).to_string(index=False))

if __name__ == "__main__":
    main()
