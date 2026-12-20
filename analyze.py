"""
On-demand analysis of ONE stock: chart reading, news, what its own history says, and an outlook.
Used by ask_bot.py (Telegram), but you can also run it directly:   python analyze.py RELIANCE
"""

import difflib
import re
import sys

import numpy as np
import pandas as pd

import scanner as S
from patterns import _pivots

NOISE = {"ANALYSE", "ANALYZE", "ANALYSIS", "PREDICT", "PREDICTION", "FORECAST", "OF", "FOR", "ON", "STOCK",
         "SHARE", "SHARES", "PLEASE", "PLZ", "ABOUT", "TELL", "ME", "WHATS", "WHAT", "IS", "THE", "OUTLOOK", "VIEW",
         "NSE", "LTD", "LIMITED", "TODAY", "TOMORROW", "/ANALYZE", "/ANALYSE", "/A", "GIVE", "SHOW", "AND", "WILL", "GO"}


# ----------------------------------------------------------------------------
# finding the stock from what you typed
# ----------------------------------------------------------------------------
def _clean(q):
    q = re.sub(r"[^A-Za-z0-9&\- /]", " ", q).upper()
    return " ".join(w for w in q.split() if w not in NOISE)


def resolve(query):
    """Return an NSE symbol for what the user typed, or None."""
    q = _clean(query)
    if not q:
        return None
    syms = set(S.DEFAULT_STOCKS) | set(S.NAMES)
    flat = q.replace(" ", "")
    if q in syms:
        return q
    if flat in syms:
        return flat
    ql = q.lower()
    best, best_len = None, 0
    for sym, al in S.NAMES.items():
        for a in al.split("|"):
            if ql == a:
                return sym
            if re.search(r"(?<![a-z0-9])" + re.escape(a) + r"(?![a-z0-9])", ql) and len(a) > best_len:
                best, best_len = sym, len(a)
    if best:
        return best
    if len(ql) >= 4:  # partial name like "hdfc" or "tata mot"
        order = {sym: i for i, sym in enumerate(S.DEFAULT_STOCKS)}   # big, well-known stocks come first
        cands = [(order.get(sym, 999), sym) for sym, al in S.NAMES.items() for a in al.split("|") if a.startswith(ql)]
        if cands:
            return min(cands)[1]
    m = difflib.get_close_matches(flat, list(syms), n=1, cutoff=0.82)
    if m:
        return m[0]
    alias_map = {a: sym for sym, al in S.NAMES.items() for a in al.split("|")}
    m = difflib.get_close_matches(ql, list(alias_map), n=1, cutoff=0.8)
    if m:
        return alias_map[m[0]]
    return flat  # maybe it is some other NSE stock; the download below will tell


def pretty_name(sym):
    al = S.NAMES.get(sym)
    return al.split("|")[0].title() if al else sym


def get_history(sym, period="5y"):
    """Daily candles from Yahoo for an NSE stock, or None."""
    try:
        import yfinance as yf
        df = yf.download(sym + ".NS", period=period, interval="1d", auto_adjust=True, progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.dropna(subset=["Close"])
        return df[["Open", "High", "Low", "Close", "Volume"]] if len(df) >= 80 else None
    except Exception:
        return None


# ----------------------------------------------------------------------------
# what this stock's own history says
# ----------------------------------------------------------------------------
def history_odds(df, today_score, step=2):
    """Among past days with a similar chart score, how did the stock move next?"""
    if len(df) < 330:
        return None
    o, c = df["Open"].values, df["Close"].values
    sc, r1, r5 = [], [], []
    for i in range(260, len(df) - 6, step):
        res = S.score_stock(df.iloc[max(0, i - 319): i + 1])
        if not res:
            continue
        entry = o[i + 1]
        if not entry or np.isnan(entry):
            continue
        sc.append(res["Score"])
        r1.append(c[i + 1] / entry - 1)
        r5.append(c[i + 5] / entry - 1)
    if not sc:
        return None
    sc, r1, r5 = np.array(sc), np.array(r1), np.array(r5)
    sim = np.abs(sc - today_score) <= 20
    n = int(sim.sum())
    out = {"n": n, "all_up1": (r1 > 0).mean() * 100, "all_up5": (r5 > 0).mean() * 100}
    if n >= 20:
        out.update(up1=(r1[sim] > 0).mean() * 100, up5=(r5[sim] > 0).mean() * 100, avg5=r5[sim].mean() * 100)
    return out


# ----------------------------------------------------------------------------
# the analysis text
# ----------------------------------------------------------------------------
def _fmt(x):
    return f"{x:,.2f}"


def analyze_df(sym, df, headlines=None, odds=True):
    res = S.score_stock(df.iloc[-320:])
    if not res:
        return f"Not enough price history for {sym}."
    c, h, l, v = df["Close"], df["High"], df["Low"], df["Volume"]
    last, prev = float(c.iloc[-1]), float(c.iloc[-2])
    chg = (last / prev - 1) * 100
    e20, e50 = S.ema(c, 20).iloc[-1], S.ema(c, 50).iloc[-1]
    e200 = S.ema(c, 200).iloc[-1] if len(c) >= 200 else None
    rv = float(S.rsi(c).iloc[-1])
    mh = S.macd_hist(c)
    vol_ratio = float(v.iloc[-1] / v.rolling(20).mean().iloc[-1]) if v.rolling(20).mean().iloc[-1] else 1.0
    hi52, lo52 = float(h.iloc[-252:].max()), float(l.iloc[-252:].min())
    pos52 = (last - lo52) / (hi52 - lo52) * 100 if hi52 > lo52 else 50
    date = pd.Timestamp(df.index[-1]).strftime("%d %b %Y")

    above = sum([last > e20, last > e50] + ([last > e200] if e200 is not None else []))
    total = 3 if e200 is not None else 2
    trend = {total: "strong uptrend (above all key averages)", 0: "strong downtrend (below all key averages)"}.get(
        above, "mixed trend (above some averages, below others)")
    if rv >= 70:
        rtxt = "overbought, may cool off"
    elif rv >= 55:
        rtxt = "strong momentum"
    elif rv >= 45:
        rtxt = "neutral"
    elif rv > 30:
        rtxt = "weak momentum"
    else:
        rtxt = "oversold, may bounce"
    macd_txt = ("bullish" if mh.iloc[-1] > 0 else "bearish") + (", strengthening" if mh.iloc[-1] > mh.iloc[-2] else ", weakening")

    # support / resistance from recent swing points
    n = min(120, len(df))
    hh, ll = h.values[-n:], l.values[-n:]
    ph, pl = _pivots(hh, ll)
    res_c = [hh[i] for i in ph if hh[i] > last * 1.002]
    sup_c = [ll[i] for i in pl if ll[i] < last * 0.998]
    resistance = min(res_c) if res_c else float(h.iloc[-20:].max())
    support = max(sup_c) if sup_c else float(l.iloc[-20:].min())
    atr = last * res["ATR%"] / 100
    sigma = float(c.pct_change().iloc[-60:].std())

    score = res["Score"]
    bias = ("BULLISH" if score >= 40 else "MILDLY BULLISH" if score >= 15 else
            "BEARISH" if score <= -40 else "MILDLY BEARISH" if score <= -15 else "NEUTRAL / MIXED")

    L = [f"{sym}  ({pretty_name(sym)})",
         f"Price {_fmt(last)} ({chg:+.1f}% today)  |  data as of {date}",
         f"52-week range {_fmt(lo52)} - {_fmt(hi52)}; price is at {pos52:.0f}% of that range", "",
         "CHART",
         f"Trend: {trend}",
         f"RSI {rv:.0f} ({rtxt}); MACD {macd_txt}; volume {vol_ratio:.1f}x average"]
    if res["Pattern"]:
        side = "bullish" if res["PatBias"] == "BULL" else "bearish"
        L.append(f"Pattern: {res['Pattern']} ({side}, {res['PatStatus']}); usual target {res['PatTarget']}, "
                 f"fails if price goes past {res['PatStop']}")
    if res["Breakout"]:
        word = "above its 20-day high" if res["Breakout"] == "UP" else "below its 20-day low"
        when = "today" if res["BrkAgo"] == 0 else f"{int(res['BrkAgo'])} day(s) ago"
        L.append(f"Breakout: closed {word} ({res['BrkLevel']}) {when}, volume {res['BrkVol']}x")
    L += [f"Nearest support {_fmt(support)}  |  nearest resistance {_fmt(resistance)}",
          f"Typical daily move about {sigma * 100:.1f}%",
          f"Chart score {score:+d} out of 100  ->  {bias}", ""]

    # news
    if headlines is not None:
        L.append("NEWS (recent headlines)")
        seen, shown, tone = set(), 0, 0
        for t in headlines:
            key = t.lower()[:60]
            if key in seen:
                continue
            seen.add(key)
            sc = S.headline_sentiment(t)
            tone += sc
            if shown < 4:
                L.append(f"{'+' if sc > 0 else '-' if sc < 0 else '.'} {t[:110]}")
                shown += 1
        if not shown:
            L.append("No recent headlines found.")
        else:
            L.append("News tone: " + ("positive" if tone >= 2 else "negative" if tone <= -2 else "mixed or quiet"))
        L.append("")

    # history
    if odds:
        o = history_odds(df, score)
        L.append("WHAT HAS TENDED TO HAPPEN (this stock's own last ~5 years)")
        if not o:
            L.append("Not enough history to measure.")
        elif "up5" not in o:
            L.append(f"Only {o['n']} past days looked like this, too few to say anything.")
        else:
            edge = o["up5"] - o["all_up5"]
            verdict = ("a slight upward lean" if edge >= 4 else "a slight downward lean" if edge <= -4
                       else "no clear edge either way")
            L.append(f"After {o['n']} past days with a similar chart score, the stock was higher "
                     f"{o['up1']:.0f}% of the time after 1 day and {o['up5']:.0f}% after 5 days "
                     f"(average 5-day move {o['avg5']:+.1f}%).")
            L.append(f"For comparison, across all days: {o['all_up1']:.0f}% and {o['all_up5']:.0f}%. That is {verdict}.")
        L.append("")

    # outlook
    L.append("OUTLOOK (odds and levels, not a promise)")
    L.append(f"Bias: {bias.lower()} for the next few days.")
    L.append(f"Likely range (about 2 of 3 times): next day {_fmt(last * (1 - sigma))} - {_fmt(last * (1 + sigma))}; "
             f"next 5 days {_fmt(last * (1 - sigma * 5 ** .5))} - {_fmt(last * (1 + sigma * 5 ** .5))}")
    L.append(f"Bullish case: a close above {_fmt(resistance)} could run to about {_fmt(resistance + 2 * atr)}; "
             f"the idea fails below {_fmt(resistance - 1.5 * atr)}.")
    L.append(f"Bearish case: a close below {_fmt(support)} could slide to about {_fmt(support - 2 * atr)}; "
             f"the idea fails above {_fmt(support + 1.5 * atr)}.")
    if abs(score) >= 40:
        direction = "LONG (buy call / futures)" if score > 0 else "SHORT (buy put / short futures)"
        L.append(f"Trade idea: {direction} near {_fmt(last)}, stop-loss {res['StopLoss']}, target {res['Target']}.")
    else:
        L.append("Trade idea: none, the chart is not decisive. Waiting for a breakout is reasonable.")
    L += ["", "Nobody can predict the future. This shows odds and levels from the chart, news and history. "
              "Not financial advice; use a stop-loss."]
    return "\n".join(L)


def analyze(query):
    """Full pipeline for a typed message. Returns the reply text."""
    sym = resolve(query)
    if not sym:
        return "Type a stock name or symbol, for example: RELIANCE, tata motors, infosys."
    df = get_history(sym)
    if df is None:
        return (f"I couldn't find price data for \"{query.strip()}\". Try the NSE symbol, for example "
                f"RELIANCE, HDFCBANK, TATAMOTORS.")
    try:
        heads = S.fetch_stock_news(sym)
    except Exception:
        heads = None
    return analyze_df(sym, df, heads)


if __name__ == "__main__":
    print(analyze(" ".join(sys.argv[1:]) or "RELIANCE"))
