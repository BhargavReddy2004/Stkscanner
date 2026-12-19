"""
Backtest: how often did the scanner's signals actually work in the past?
------------------------------------------------------------------------
Run:   python backtest.py            (about 3-6 minutes, uses real Yahoo data)

For many past days and every F&O stock it asks: "what would the scanner have said
that evening?"  Then it checks what the stock did afterwards, assuming you buy
(or short) at the NEXT day's open and hold for 1, 3, 5 or 10 sessions.

Output: a table printed on screen, backtest_results.csv, and (if the Telegram
secrets are set) a short summary message.

HONEST LIMITS (read these):
 * Uses today's F&O stock list, so stocks that were dropped or fell apart are missing
   (survivorship bias makes results look slightly better than reality).
 * Brokerage, taxes and slippage are NOT subtracted. Real results will be lower.
 * Samples overlap in time, so treat numbers as a rough guide, not proof.
 * The past does not guarantee the future.
"""

import os
import sys
import time

import numpy as np
import pandas as pd

import scanner as S

HORIZONS = [1, 3, 5, 10]
STEP = 3            # test every 3rd day to keep it fast
MIN_BARS = 260      # need history for the 200-day average
WINDOW = 320        # bars of history given to the scorer each time


def collect(prices):
    """One row per (stock, day) with the scanner's signal and the later returns."""
    rows = []
    n_stocks = len(prices)
    t0 = time.time()
    for k, (sym, df) in enumerate(prices.items(), 1):
        df = df.dropna(subset=["Open", "High", "Low", "Close"])
        o, c = df["Open"].values, df["Close"].values
        last_i = len(df) - 1 - max(HORIZONS)
        for i in range(MIN_BARS, last_i + 1, STEP):
            res = S.score_stock(df.iloc[max(0, i - WINDOW + 1): i + 1])
            if not res:
                continue
            entry = o[i + 1]
            if not entry or np.isnan(entry):
                continue
            row = {"Stock": sym, "Date": df.index[i], "Score": res["Score"],
                   "Breakout": res["Breakout"], "BrkAgo": res["BrkAgo"], "BrkVol": res["BrkVol"],
                   "PatBias": res["PatBias"], "PatStatus": res["PatStatus"]}
            for n in HORIZONS:
                row[f"R{n}"] = c[i + n] / entry - 1
            rows.append(row)
        if k % 20 == 0 or k == n_stocks:
            print(f"  {k}/{n_stocks} stocks done ({time.time() - t0:.0f}s)")
    return pd.DataFrame(rows)


def summarise(d):
    """Hit rate and average return for each signal type, versus the baseline."""
    d = d.copy()
    d["BrkAgo"] = pd.to_numeric(d["BrkAgo"], errors="coerce")
    d["BrkVol"] = pd.to_numeric(d["BrkVol"], errors="coerce")
    base_up = {n: (d[f"R{n}"] > 0).mean() * 100 for n in HORIZONS}

    groups = [
        ("Bullish score 40+ (buy)", d["Score"] >= 40, +1),
        ("Strong bullish 60+ (buy)", d["Score"] >= 60, +1),
        ("Bullish breakout today (buy)", (d["Breakout"] == "UP") & (d["BrkAgo"] == 0), +1),
        ("Bullish breakout + high volume (buy)", (d["Breakout"] == "UP") & (d["BrkAgo"] == 0) & (d["BrkVol"] >= 1.5), +1),
        ("Bullish chart pattern breakout (buy)", (d["PatBias"] == "BULL") & (d["PatStatus"] == "breakout"), +1),
        ("Bullish chart pattern forming (buy)", (d["PatBias"] == "BULL") & (d["PatStatus"] == "forming"), +1),
        ("Bullish candlestick reversal (buy)", (d["PatBias"] == "BULL") & (d["PatStatus"] == "candle"), +1),
        ("Bearish score -40 or lower (short)", d["Score"] <= -40, -1),
        ("Bearish chart pattern breakdown (short)", (d["PatBias"] == "BEAR") & (d["PatStatus"] == "breakout"), -1),
        ("Bearish chart pattern forming (short)", (d["PatBias"] == "BEAR") & (d["PatStatus"] == "forming"), -1),
        ("Bearish candlestick reversal (short)", (d["PatBias"] == "BEAR") & (d["PatStatus"] == "candle"), -1),
        ("Strong bearish -60 or lower (short)", d["Score"] <= -60, -1),
        ("Bearish breakdown today (short)", (d["Breakout"] == "DOWN") & (d["BrkAgo"] == 0), -1),
        ("Breakdown + high volume (short)", (d["Breakout"] == "DOWN") & (d["BrkAgo"] == 0) & (d["BrkVol"] >= 1.5), -1),
    ]
    out = []
    for name, mask, sign in groups:
        sub = d[mask]
        for n in HORIZONS:
            if len(sub) < 30:
                out.append({"Signal": name, "Hold": f"{n}d", "Trades": len(sub), "HitRate%": np.nan,
                            "AvgReturn%": np.nan, "Baseline%": np.nan, "Edge(pp)": np.nan})
                continue
            r = sub[f"R{n}"] * sign
            hit = (r > 0).mean() * 100
            base = base_up[n] if sign > 0 else 100 - base_up[n]
            out.append({"Signal": name, "Hold": f"{n}d", "Trades": len(sub), "HitRate%": round(hit, 1),
                        "AvgReturn%": round(r.mean() * 100, 2), "Baseline%": round(base, 1),
                        "Edge(pp)": round(hit - base, 1)})
    base_row = {"Signal": "ALL stock-days (baseline, buy)", "Hold": "-", "Trades": len(d)}
    return pd.DataFrame(out), base_up, base_row


def verdict(edge):
    if pd.isna(edge):
        return "too few trades"
    if edge >= 3:
        return "some edge"
    if edge <= -3:
        return "worse than chance"
    return "no clear edge"


def send_telegram(text):
    token, chat = os.environ.get("TELEGRAM_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat:
        return
    try:
        import requests
        requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                      data={"chat_id": chat, "text": text[:4000]}, timeout=30)
        print("Telegram summary sent.")
    except Exception as e:
        print("Telegram failed:", e)


def main():
    symbols = S.load_symbols()
    print(f"Backtesting {len(symbols)} stocks (live Yahoo Finance history) ...")
    prices = S.download_prices(symbols, period="5y")
    if not prices:
        print("No data downloaded. Check your internet connection.")
        return
    d = collect(prices)
    if d.empty:
        print("Not enough history to backtest.")
        return
    table, base_up, base_row = summarise(d)

    folder = os.path.dirname(os.path.abspath(__file__))
    table.to_csv(os.path.join(folder, "backtest_results.csv"), index=False)

    pd.set_option("display.width", 200)
    pd.set_option("display.max_colwidth", 60)
    print(f"\nTested {len(d):,} stock-days from {d['Date'].min().date()} to {d['Date'].max().date()}")
    print("Baseline: % of ALL stock-days that closed higher after N days: " +
          ", ".join(f"{n}d {base_up[n]:.1f}%" for n in HORIZONS))
    print("\nHit rate = % of trades that made money. Edge = hit rate minus baseline (percentage points).\n")
    print(table.to_string(index=False))

    # short summary for Telegram: the 5-day view
    lines = [f"Backtest: {len(d):,} stock-days, {d['Date'].min().date()} to {d['Date'].max().date()}",
             "Holding 5 days, entry at next day's open:", ""]
    for name in table["Signal"].unique():
        r = table[(table["Signal"] == name) & (table["Hold"] == "5d")].iloc[0]
        if pd.isna(r["HitRate%"]):
            lines.append(f"{name}: too few trades")
        else:
            lines.append(f"{name}: hit {r['HitRate%']}% (baseline {r['Baseline%']}%), avg {r['AvgReturn%']:+.2f}%, "
                         f"{verdict(r['Edge(pp)'])}")
    lines += ["", "Costs and taxes not included. Past results do not guarantee future results."]
    summary = "\n".join(lines)
    print("\n" + summary)
    send_telegram(summary)


if __name__ == "__main__":
    main()
