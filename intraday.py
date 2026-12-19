"""
Intraday breakout alerts
------------------------
Runs every ~15 minutes while the NSE market is open (scheduled by GitHub Actions).
Sends a Telegram alert the FIRST time, each day, that a stock:
   * trades above its previous 20-day high  -> BULLISH BREAKOUT
   * trades below its previous 20-day low   -> BEARISH BREAKDOWN

Each stock is alerted only once per direction per day (remembered in alerted.json).

Manual test any time (ignores the market-hours check):   python intraday.py --force

NOTES
 * Prices come from Yahoo Finance and can be delayed by several minutes.
 * GitHub's scheduler can also run 5-20 minutes late, so this is for awareness,
   NOT for split-second trading.
 * A breakout seen mid-day can still fail by the close. Check the chart first.
 * Not financial advice.
"""

import json
import os
import sys
from datetime import datetime, timedelta, timezone

import pandas as pd

import scanner as S

IST = timezone(timedelta(hours=5, minutes=30))
OPEN_MIN = 9 * 60 + 20      # 9:20 AM
CLOSE_MIN = 15 * 60 + 30    # 3:30 PM
SESSION_START = 9 * 60 + 15
SESSION_LEN = 375           # minutes in the NSE session
LOOKBACK = 20
BUFFER = 0.002              # must clear the level by 0.2% to count (avoids tiny pokes)
STATE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "alerted.json")


def market_open_now(now):
    minutes = now.hour * 60 + now.minute
    return now.weekday() < 5 and OPEN_MIN <= minutes <= CLOSE_MIN


def session_fraction(now):
    """How much of today's trading session has passed (0.05 - 1.0)."""
    minutes = now.hour * 60 + now.minute - SESSION_START
    return max(0.05, min(1.0, minutes / SESSION_LEN))


def detect(prices, today, frac):
    """Return (bullish_breakouts, bearish_breakdowns) as lists of dicts."""
    ups, downs = [], []
    for sym, df in prices.items():
        if pd.Timestamp(df.index[-1]).date() != today:
            continue  # no candle for today (holiday, or Yahoo has not updated)
        hist = df.iloc[:-1]
        if len(hist) < 30:
            continue
        hi = float(hist["High"].iloc[-LOOKBACK:].max())
        lo = float(hist["Low"].iloc[-LOOKBACK:].min())
        last = float(df["Close"].iloc[-1])
        prev_close = float(hist["Close"].iloc[-1])
        avg_vol = float(hist["Volume"].iloc[-LOOKBACK:].mean())
        pace = float(df["Volume"].iloc[-1]) / (avg_vol * frac) if avg_vol else 0.0
        h, l, c = hist["High"], hist["Low"], hist["Close"]
        tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
        atr = float(tr.rolling(14).mean().iloc[-1])
        item = {"sym": sym, "last": last, "chg": (last / prev_close - 1) * 100, "pace": pace}
        if last > hi * (1 + BUFFER):
            item.update(level=hi, pct=(last / hi - 1) * 100, sl=last - 1.5 * atr, tg=last + 3 * atr)
            ups.append(item)
        elif last < lo * (1 - BUFFER):
            item.update(level=lo, pct=(lo / last - 1) * 100, sl=last + 1.5 * atr, tg=last - 3 * atr)
            downs.append(item)
    ups.sort(key=lambda x: -x["pace"])
    downs.sort(key=lambda x: -x["pace"])
    return ups, downs


def load_state(today):
    try:
        with open(STATE_FILE) as f:
            st = json.load(f)
        if st.get("date") == str(today):
            return st
    except Exception:
        pass
    return {"date": str(today), "UP": [], "DOWN": []}


def save_state(st):
    with open(STATE_FILE, "w") as f:
        json.dump(st, f)


def format_message(ups, downs, now):
    def line(x, word):
        hv = " HIGH VOLUME" if x["pace"] >= 1.5 else ""
        return (f"{x['sym']}  {x['last']:.2f} ({x['chg']:+.1f}% today)\n"
                f"   {word} {x['level']:.2f} by {x['pct']:.1f}%, volume pace {x['pace']:.1f}x{hv}\n"
                f"   SL {x['sl']:.2f}  Target {x['tg']:.2f}")
    parts = [f"LIVE BREAKOUT ALERT  {now.strftime('%I:%M %p')} IST"]
    if ups:
        parts.append("\nBULLISH BREAKOUT (above 20-day high)\n" + "\n".join(line(x, "broke") for x in ups[:10]))
    if downs:
        parts.append("\nBEARISH BREAKDOWN (below 20-day low)\n" + "\n".join(line(x, "broke") for x in downs[:10]))
    parts.append("\nPrices may be delayed a few minutes. Breakouts can fail, so check the chart. Not advice.")
    return "\n".join(parts)[:4000]


def send_telegram(text):
    token, chat = os.environ.get("TELEGRAM_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat:
        print("Telegram secrets not set, message below:\n" + text)
        return
    try:
        import requests
        requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                      data={"chat_id": chat, "text": text}, timeout=30)
        print("Telegram alert sent.")
    except Exception as e:
        print("Telegram failed:", e)


def main():
    force = "--force" in sys.argv
    now = datetime.now(IST)
    today = now.date()
    if not market_open_now(now) and not force:
        print(f"Market closed ({now.strftime('%a %H:%M')} IST). Nothing to do.")
        return

    symbols = S.load_symbols()
    prices = S.download_prices(symbols, period="6mo")
    if not prices:
        print("No data downloaded.")
        return

    ups, downs = detect(prices, today, session_fraction(now))
    print(f"{len(ups)} bullish breakouts and {len(downs)} bearish breakdowns right now")

    st = load_state(today)
    new_up = [x for x in ups if x["sym"] not in st["UP"]]
    new_dn = [x for x in downs if x["sym"] not in st["DOWN"]]
    if new_up or new_dn:
        send_telegram(format_message(new_up, new_dn, now))
        st["UP"] += [x["sym"] for x in new_up]
        st["DOWN"] += [x["sym"] for x in new_dn]
    else:
        print("No NEW breakouts since the last check.")
    save_state(st)


if __name__ == "__main__":
    main()
