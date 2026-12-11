"""Backtest du bot XAU/USD (H1) + comparaison de variantes."""
import itertools
import math
import os

import numpy as np
import pandas as pd

import bot

COST_USD = 0.40
MAX_HOLD = 48
WARMUP = 250
MIN_TRADES = 30


def signals(df, lo, hi, session):
    rsi, prev = df["rsi"], df["rsi"].shift(1)
    close = df["Close"]
    up = (df["ema50"] > df["ema200"]) & (close > df["ema200"])
    down = (df["ema50"] < df["ema200"]) & (close < df["ema200"])
    buy = up & (prev < lo) & (rsi >= lo)
    sell = down & (prev > hi) & (rsi <= hi)
    side = np.where(buy, 1, np.where(sell, -1, 0))
    if session:
        idx = df.index
        if idx.tz is None:
            idx = idx.tz_localize("UTC")
        hours = idx.tz_convert("UTC").hour
        ok = (hours >= session[0]) & (hours < session[1])
        side = np.where(ok, side, 0)
    return side


def simulate(df, side, sl_mult, tp_mult, start, end):
    o, h = df["Open"].values, df["High"].values
    lo_, c = df["Low"].values, df["Close"].values
    atr = df["atr"].values
    rs = []
    i = max(start, WARMUP)
    end = min(end, len(df) - 2)
    while i < end:
        s = side[i]
        if s == 0 or math.isnan(atr[i]) or atr[i] <= 0:
            i += 1
            continue
        entry, a = o[i + 1], atr[i]
        sl = entry - s * sl_mult * a
        tp = entry + s * tp_mult * a
        last = min(i + MAX_HOLD, len(df) - 1)
        exit_price, j = c[last], last
        for j in range(i + 1, last + 1):
            hit_sl = lo_[j] <= sl if s == 1 else h[j] >= sl
            hit_tp = h[j] >= tp if s == 1 else lo_[j] <= tp
            if hit_sl:
                exit_price = sl
                break
            if hit_tp:
                exit_price = tp
                break
        rs.append(((exit_price - entry) * s - COST_USD) / (sl_mult * a))
        i = max(j, i + 1)
    return rs


def stats(rs):
    n = len(rs)
    if n == 0:
        return dict(n=0, win=0, avg=0, total=0, pf=0, dd=0, streak=0)
    r = np.array(rs)
    wins, losses = r[r > 0].sum(), -r[r < 0].sum()
    eq = np.cumsum(r)
    dd = float((np.maximum.accumulate(eq) - eq).max())
    streak = cur = 0
    for x in r:
        cur = cur + 1 if x < 0 else 0
        streak = max(streak, cur)
    return dict(n=n, win=100 * (r > 0).mean(), avg=r.mean(), total=r.sum(),
                pf=(wins / losses) if losses > 0 else float("inf"),
                dd=dd, streak=streak)


def fmt(name, s):
    pf = "inf" if s["pf"] == float("inf") else f"{s['pf']:.2f}"
    return (f"{name}\n  trades {s['n']} | gagnants {s['win']:.0f}% | "
            f"moy {s['avg']:+.2f}R | total {s['total']:+.1f}R\n"
            f"  facteur de profit {pf} | pire baisse {s['dd']:.1f}R | "
            f"pire serie de pertes {s['streak']}")


def run(df):
    df = bot.add_indicators(df.copy())
    n = len(df)
    split = int(n * 0.7)
    grid = list(itertools.product(
        [1.0, 1.5, 2.0],
        [2.0, 3.0, 4.0],
        [(40, 60), (35, 65), (45, 55)],
        [None, (7, 20)],
    ))
    cache, rows = {}, []
    for sl, tp, (lo, hi), sess in grid:
        key = (lo, hi, sess)
        if key not in cache:
            cache[key] = signals(df, lo, hi, sess)
        side = cache[key]
        train = stats(simulate(df, side, sl, tp, 0, split))
        test = stats(simulate(df, side, sl, tp, split, n))
        rows.append(((sl, tp, lo, hi, sess), train, test))

    base_cfg = (1.5, 3.0, 40, 60, None)
    base = next(r for r in rows if r[0] == base_cfg)
    ranked = sorted([r for r in rows if r[1]["n"] >= MIN_TRADES],
                    key=lambda r: r[1]["avg"], reverse=True)[:3]

    def label(c):
        sess = f"{c[4][0]}h-{c[4][1]}h UTC" if c[4] else "24h"
        return f"SL {c[0]}xATR, TP {c[1]}xATR, RSI {c[2]}/{c[3]}, {sess}"

    first, last = df.index[0].date(), df.index[-1].date()
    out = [f"BACKTEST OR H1 - {first} a {last} ({n} bougies)",
           f"Cout par trade : {COST_USD} $. Resultats en R (1R = perte au stop).",
           "", "== STRATEGIE ACTUELLE ==",
           fmt("Apprentissage (70% ancien)", base[1]),
           fmt("Validation (30% recent, jamais vu)", base[2]), ""]
    out.append("== 3 MEILLEURES VARIANTES (choisies sur l'apprentissage) ==")
    for k, (cfg, tr, te) in enumerate(ranked, 1):
        out += [f"#{k} {label(cfg)}", fmt("  Apprentissage", tr),
                fmt("  Validation", te), ""]
    ok = [r for r in ranked if r[2]["n"] >= 15 and r[2]["avg"] > 0]
    out.append("LECTURE : une variante n'est credible que si la validation "
               "reste positive avec assez de trades. "
               + (f"{len(ok)} sur 3 le sont ici." if ranked
                  else "Pas assez de trades pour conclure.")
               + " Ce n'est ni une garantie, ni un conseil financier.")
    return "\n".join(out)


def main():
    report = run(bot.fetch())
    print(report)
    if os.environ.get("TELEGRAM_TOKEN") and os.environ.get("TELEGRAM_CHAT_ID"):
        for k in range(0, len(report), 3800):
            bot.send_telegram(report[k:k + 3800])


if __name__ == "__main__":
    main()
