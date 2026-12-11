"""Bot de signaux XAU/USD (H1) -> Telegram.

Strategie : CASSURE (breakout) en tendance forte, rapport risque/gain 1:4.
- Tendance haussiere : EMA50 > EMA200 et cloture > EMA200
- Tendance baissiere : EMA50 < EMA200 et cloture < EMA200
- Tendance FORTE : ecart EMA50/EMA200 >= 2 x ATR
- ACHAT : la cloture casse le plus haut des 40 bougies precedentes
- VENTE : la cloture casse le plus bas des 40 bougies precedentes
- Stop loss = 1 x ATR(14), Take profit = 4 x ATR(14)
"""
import os
import sys

import pandas as pd
import requests

SYMBOL = "GC=F"
RSI_LEN = 14
ATR_LEN = 14
BREAKOUT_LEN = 40
STRENGTH_MIN = 2.0
SL_MULT = 1.0
TP_MULT = 4.0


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


def add_breakout(df: pd.DataFrame) -> pd.DataFrame:
    n = BREAKOUT_LEN
    df["hh"] = df["High"].rolling(n).max().shift(1)
    df["ll"] = df["Low"].rolling(n).min().shift(1)
    df["strength"] = (df["ema50"] - df["ema200"]).abs() / df["atr"]
    return df


def find_signal(df: pd.DataFrame):
    now, prev = df.iloc[-2], df.iloc[-3]
    price, atr = float(now["Close"]), float(now["atr"])
    up = now["ema50"] > now["ema200"] and price > now["ema200"]
    down = now["ema50"] < now["ema200"] and price < now["ema200"]
    strong = now["strength"] >= STRENGTH_MIN

    side = None
    if strong and up and price > now["hh"] and prev["Close"] <= prev["hh"]:
        side = "ACHAT"
    elif strong and down and price < now["ll"] and prev["Close"] >= prev["ll"]:
        side = "VENTE"
    if side is None:
        return None

    sl_dist, tp_dist = SL_MULT * atr, TP_MULT * atr
    sign = 1 if side == "ACHAT" else -1
    return (
        f"SIGNAL {side} OR (XAU/USD) - H1 - cassure 40, risque/gain 1:4\n"
        f"Bougie cloturee : {df.index[-2]}\n"
        f"Prix de reference : {price:.2f}\n"
        f"Stop loss : {price - sign * sl_dist:.2f} (distance {sl_dist:.2f})\n"
        f"Take profit : {price + sign * tp_dist:.2f} (distance {tp_dist:.2f})\n\n"
        "Dans MT5, applique les DISTANCES au prix affiche chez ton courtier. "
        "Risque max 1% du capital par trade. Environ 7 trades sur 10 "
        "perdent : c'est normal avec ce style. A tester en demo. "
        "Aucun gain garanti."
    )


def send_telegram(text: str) -> None:
    token = os.environ["TELEGRAM_TOKEN"]
    chat_id = os.environ["TELEGRAM_CHAT_ID"]
    r = requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                      data={"chat_id": chat_id, "text": text}, timeout=30)
    r.raise_for_status()


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1].strip().lower() == "test":
        send_telegram("Test OK : ton bot de signaux sur l'or est bien branche.")
        return
    df = add_breakout(add_indicators(fetch()))
    if len(df) < 250:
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
