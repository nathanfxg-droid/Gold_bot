"""Recherche de strategies XAU/USD (H1), RR minimum 1:3, test robuste."""
import itertools
import os

import numpy as np
import pandas as pd

import backtest
import bot

FOLDS = 5
RR_LIST = [3.0, 4.0]
SL_LIST = [1.0, 1.5, 2.0]
MIN_TRADES = 60


def extra(df):
    df = bot.add_indicators(df.copy())
    df["ema20"] = df["Close"].ewm(span=20, adjust=False).mean()
    for n in (20, 40):
        df[f"hh{n}"] = df["High"].rolling(n).max().shift(1)
        df[f"ll{n}"] = df["Low"].rolling(n).min().shift(1)
    df["strength"] = (df["ema50"] - df["ema200"]).abs() / df["atr"]
    return df


def base_signal(df, fam, p):
    c, rsi = df["Close"], df["rsi"]
    up = (df["ema50"] > df["ema200"]) & (c > df["ema200"])
    down = (df["ema50"] < df["ema200"]) & (c < df["ema200"])
    if fam == "pullback":
        lo, hi = p
        buy = up & (rsi.shift(1) < lo) & (rsi >= lo)
        sell = down & (rsi.shift(1) > hi) & (rsi <= hi)
    elif fam == "breakout":
        n = p
        buy = up & (c > df[f"hh{n}"]) & (c.shift(1) <= df[f"hh{n}"].shift(1))
        sell = down & (c < df[f"ll{n}"]) & (c.shift(1) >= df[f"ll{n}"].shift(1))
    elif fam == "emacross":
        x = df["ema20"] - df["ema50"]
        buy = up & (x > 0) & (x.shift(1) <= 0)
        sell = down & (x < 0) & (x.shift(1) >= 0)
    else:
        lo, hi = p
        buy = (rsi.shift(1) < lo) & (rsi >= lo)
        sell = (rsi.shift(1) > hi) & (rsi <= hi)
    return np.where(buy, 1, np.where(sell, -1, 0))


def apply_filters(df, side, session, strength):
    if session:
        idx = df.index
        if idx.tz is None:
            idx = idx.tz_localize("UTC")
        h = idx.tz_convert("UTC").hour
        side = np.where((h >= session[0]) & (h < session[1]), side, 0)
    if strength:
        side = np.where(df["strength"].values >= strength, side, 0)
    return side


def evaluate(df, side, sl, rr, bounds):
    return [backtest.simulate(df, side, sl, sl * rr, a, b) for a, b in bounds]


def fold_bounds(n):
    start = backtest.WARMUP
    edges = np.linspace(start, n, FOLDS + 1).astype(int)
    return [(edges[k], edges[k + 1]) for k in range(FOLDS)]


def summarize(per):
    sel = [r for f in per[:-1] for r in f]
    fold_avgs = [np.mean(f) if f else 0.0 for f in per[:-1]]
    return dict(
        n_sel=len(sel),
        avg_sel=float(np.mean(sel)) if sel else 0.0,
        pos=sum(1 for f, a in zip(per[:-1], fold_avgs) if f and a > 0),
        fold_avgs=fold_avgs,
        val=backtest.stats(per[-1]),
        sel_stats=backtest.stats(sel),
    )


def passes(s):
    return s["pos"] >= 3 and s["n_sel"] >= MIN_TRADES and s["avg_sel"] > 0.10


def run(raw):
    df = extra(raw)
    n = len(df)
    bounds = fold_bounds(n)
    sig_sets = ([("pullback", p) for p in [(40, 60), (35, 65), (45, 55)]]
                + [("breakout", 20), ("breakout", 40)]
                + [("emacross", None)]
                + [("meanrev", (25, 75)), ("meanrev", (20, 80))])
    rows = []
    for fam, p in sig_sets:
        raw_side = base_signal(df, fam, p)
        for sess, stg in itertools.product([None, (7, 20)], [0, 2.0]):
            side = apply_filters(df, raw_side, sess, stg)
            for sl, rr in itertools.product(SL_LIST, RR_LIST):
                s = summarize(evaluate(df, side, sl, rr, bounds))
                rows.append(((fam, p, sess, stg, sl, rr), s))

    rng = np.random.default_rng(42)
    rand_pass = rand_pos_val = 0
    rand_total = len(rows)
    for k in range(rand_total):
        sl, rr = SL_LIST[k % len(SL_LIST)], RR_LIST[(k // 3) % len(RR_LIST)]
        r = rng.random(n)
        side = np.where(r < 0.006, 1, np.where(r > 0.994, -1, 0))
        s = summarize(evaluate(df, side, sl, rr, bounds))
        if passes(s):
            rand_pass += 1
            rand_pos_val += s["val"]["avg"] > 0

    ok = [r for r in rows if passes(r[1])]
    ok.sort(key=lambda r: (r[1]["pos"], r[1]["avg_sel"]), reverse=True)

    def label(c):
        fam, p, sess, stg, sl, rr = c
        names = {"pullback": "pullback tendance", "breakout": "cassure",
                 "emacross": "croisement EMA20/50", "meanrev": "retour moyenne"}
        pr = f" {p}" if p is not None else ""
        se = f"{sess[0]}h-{sess[1]}h UTC" if sess else "24h"
        return (f"{names[fam]}{pr}, SL {sl}xATR, TP {sl*rr:g}xATR (1:{rr:g}), "
                f"{se}, force>={stg}")

    first, last = df.index[0].date(), df.index[-1].date()
    out = [f"RECHERCHE OR H1 - {first} a {last}",
           f"{len(rows)} reglages testes, RR min 1:3, cout {backtest.COST_USD}$/trade.",
           "Selection : periodes 1-4 | Validation : periode 5 (recente, jamais vue)",
           "", f"Reglages qui passent le filtre (>=3/4 periodes positives, "
           f">={MIN_TRADES} trades, moy >0.10R) : {len(ok)} sur {len(rows)}",
           f"TEMOIN au hasard : {rand_pass} sur {rand_total} passent le meme "
           f"filtre ({rand_pos_val} restent positifs en validation).",
           "=> Si les chiffres reels ne depassent pas nettement le temoin, "
           "il n'y a pas de preuve d'avantage.", ""]
    for k, (cfg, s) in enumerate(ok[:5], 1):
        v = s["val"]
        folds = " ".join(f"{a:+.2f}" for a in s["fold_avgs"])
        out += [f"#{k} {label(cfg)}",
                f"  periodes 1-4 : {s['n_sel']} trades, moy {s['avg_sel']:+.2f}R "
                f"(par periode : {folds})",
                backtest.fmt("  VALIDATION (periode 5)", v), ""]
    if not ok:
        out.append("Aucun reglage ne passe le filtre : pas de strategie "
                   "robuste trouvee dans ces familles.")
        best = sorted(rows, key=lambda r: r[1]["avg_sel"], reverse=True)[:1]
        for cfg, s in best:
            out += ["", "Meilleur reglage tout de meme (a ne pas utiliser seul) :",
                    label(cfg), backtest.fmt("  VALIDATION", s["val"])]
    out.append("\nPas un conseil financier. Aucun gain garanti. "
               "Valide toujours en demo avant de risquer de l'argent.")
    return "\n".join(out)


def main():
    report = run(bot.fetch())
    print(report)
    if os.environ.get("TELEGRAM_TOKEN") and os.environ.get("TELEGRAM_CHAT_ID"):
        for k in range(0, len(report), 3800):
            bot.send_telegram(report[k:k + 3800])


if __name__ == "__main__":
    main()
