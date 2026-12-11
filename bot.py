"""Bot de signaux XAU/USD (H1) -> Telegram.

Tendance : EMA50 vs EMA200. Entree sur retour du RSI(14) apres repli.
Stop loss = 1.5 x ATR, take profit = 3 x ATR.
Prix Yahoo (GC=F) : utilise les DISTANCES SL/TP sur le prix de MT5.
"""
import os
import sys

import pandas as pd
import requests

SYMBOL = "GC=F"
RSI_LEN = 14
ATR_LEN = 14
SL_MULT = 1.5
TP_MULT = 3.0


def fetch() -> pd.DataFrame:
    import yfinance as yf

    df = yf.download(SYMBOL, period="700d", interval="1h",
                     progress=False, auto_adjust=True)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df.dropna()


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    close, high, low = df["Close"], df["High"], df["Low"]
    df["ema50"] = close.ewm(span=50, adjust=False).mean()
    df["ema200"] = close.ewm(span=200, adjust=False).mean()

    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / RSI_LEN, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / RSI_LEN, adjust=False).mean()
    rs = gain / loss.replace(0, float("nan"))
    df["rsi"] = 100 - 100 / (1 + rs)

    prev_close = close.shift(1)
    tr = pd.concat([high - low,
                    (high - prev_close).abs(),
                    (low - prev_close).abs()], axis=1).max(axis=1)
    df["atr"] = tr.ewm(alpha=1 / ATR_LEN, adjust=False).mean()
    return df


def find_signal(df: pd.DataFrame):
    now, prev = df.iloc[-2], df.iloc[-3]
    price, atr = float(now["Close"]), float(now["atr"])
    up = now["ema50"] > now["ema200"] and price > now["ema200"]
    down = now["ema50"] < now["ema200"] and price < now["ema200"]

    side = None
    if up and prev["rsi"] < 40 <= now["rsi"]:
        side = "ACHAT"
    elif down and prev["rsi"] > 60 >= now["rsi"]:
        side = "VENTE"
    if side is None:
        return None

    sl_dist, tp_dist = SL_MULT * atr, TP_MULT * atr
    sign = 1 if side == "ACHAT" else -1
    return (
        f"SIGNAL {side} OR (XAU/USD) - H1\n"
        f"Bougie cloturee : {df.index[-2]}\n"
        f"Prix de reference : {price:.2f}\n"
        f"Stop loss : {price - sign * sl_dist:.2f} (distance {sl_dist:.2f})\n"
        f"Take profit : {price + sign * tp_dist:.2f} (distance {tp_dist:.2f})\n"
        f"RSI : {now['rsi']:.1f}\n\n"
        "Dans MT5, applique les DISTANCES au prix affiche chez ton courtier. "
        "A tester en demo. Aucun gain garanti."
    )


def send_telegram(text: str) -> None:
    token = os.environ["TELEGRAM_TOKEN"]
    chat_id = os.environ["TELEGRAM_CHAT_ID"]
    r = requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                      data={"chat_id": chat_id, "text": text}, timeout=30)
    r.raise_for_status()


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "test":
        send_telegram("Test OK : ton bot de signaux sur l'or est bien branche.")
        return
    df = add_indicators(fetch())
    if len(df) < 210:
        print("Pas assez de donnees.")
        return
    msg = find_signal(df)
    if msg:
        send_telegram(msg)
        print("Signal envoye.")
    else:
        print("Pas de signal cette heure.")


if __name__ == "__main__":
    main()
