"""
Шаг 3: из цены считаем признаки (features).
Читаем data/btc_daily.csv, добавляем колонки-признаки, сохраняем в data/btc_features.csv
"""
import pandas as pd

def add_features(df):
    """Принимает таблицу со свечами, возвращает её же + новые колонки-признаки."""

    # 1) ДОХОДНОСТЬ за день: на сколько % изменился close к вчерашнему close.
    #    pct_change() сам делит (сегодня - вчера) / вчера. Первая строка будет пустой (нет "вчера").
    df["return_1d"] = df["close"].pct_change()

    # 2) СКОЛЬЗЯЩИЕ СРЕДНИЕ: средняя цена закрытия за последние N дней.
    #    rolling(N).mean() = "окно" в N дней, движется по таблице и считает среднее.
    df["ma_10"] = df["close"].rolling(10).mean()   # среднесрочный тренд
    df["ma_30"] = df["close"].rolling(30).mean()   # более долгий тренд

    # 3) МОМЕНТУМ за 10 дней: на сколько % цена изменилась за 10 дней (а не за 1).
    #    pct_change(10) = (сегодня - 10_дней_назад) / 10_дней_назад.
    df["momentum_10"] = df["close"].pct_change(10)

    # 4) Удобный сигнал-источник: насколько цена выше/ниже своей средней (в %).
    #    Положительное -> цена над средней (рынок "горячий"), отрицательное -> под средней.
    df["price_vs_ma30"] = (df["close"] - df["ma_30"]) / df["ma_30"]

    return df

def main():
    df = pd.read_csv("data/btc_daily.csv", parse_dates=["date"])
    df = add_features(df)

    df.to_csv("data/btc_features.csv", index=False)
    print(f"Готово: {len(df)} строк, добавлены признаки.")
    print("\nКолонки теперь:", list(df.columns))

    # Покажем последние 5 дней с новыми признаками (округлим для читаемости).
    cols = ["date", "close", "return_1d", "ma_10", "ma_30", "momentum_10", "price_vs_ma30"]
    num_cols = ["close", "return_1d", "ma_10", "ma_30", "momentum_10", "price_vs_ma30"]
    out = df[cols].tail().copy()
    out[num_cols] = out[num_cols].round(4)   # округляем только числа, дату не трогаем
    print("\n--- последние 5 дней ---")
    print(out.to_string(index=False))

if __name__ == "__main__":
    main()
