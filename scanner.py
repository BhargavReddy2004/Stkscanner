"""
NSE Stock Scanner  -  Bullish / Bearish ranking from daily charts
-----------------------------------------------------------------
HOW TO RUN (Windows, in the VS Code terminal):
    python -m pip install pandas numpy yfinance
    python scanner.py

It downloads daily prices for F&O stocks, scores each one from -100 (very
bearish) to +100 (very bullish) using trend, momentum, breakout and volume,
then saves:
    results.csv        every stock with its score and reasons
    report.pdf         nicely formatted report (opens automatically on a laptop, sent to Telegram)

Want to scan other stocks?  Create a file called stocks.txt in this folder,
one NSE symbol per line (e.g. RELIANCE), and the scanner will use that instead.

This is an educational tool, not financial advice. Always check the chart yourself.
"""

import os
import sys
import time
import webbrowser
from datetime import datetime

import numpy as np
import pandas as pd

from patterns import best_pattern
from report_pdf import build_pdf

# ----------------------------------------------------------------------------
# 1. STOCK LIST  (NSE F&O stocks, edit freely or use stocks.txt)
# ----------------------------------------------------------------------------
DEFAULT_STOCKS = """
RELIANCE TCS HDFCBANK ICICIBANK INFY SBIN BHARTIARTL ITC LT KOTAKBANK AXISBANK
HINDUNILVR BAJFINANCE MARUTI SUNPHARMA TITAN ULTRACEMCO ASIANPAINT NTPC POWERGRID
ONGC TATAMOTORS TATASTEEL JSWSTEEL ADANIENT ADANIPORTS COALINDIA WIPRO HCLTECH
TECHM NESTLEIND BAJAJFINSV BRITANNIA CIPLA DRREDDY DIVISLAB EICHERMOT HEROMOTOCO
HINDALCO GRASIM INDUSINDBK APOLLOHOSP BPCL TATACONSUM SBILIFE HDFCLIFE
M&M BAJAJ-AUTO SHRIRAMFIN LTIM TRENT BEL HAL
ABB ACC AMBUJACEM AUROPHARMA BANDHANBNK BANKBARODA BERGEPAINT BIOCON BOSCHLTD
CANBK CHOLAFIN COFORGE COLPAL CONCOR CUMMINSIND DABUR DLF ESCORTS FEDERALBNK
GAIL GLENMARK GODREJCP GODREJPROP HAVELLS HDFCAMC ICICIGI ICICIPRULI IDFCFIRSTB
IEX IGL INDHOTEL INDIGO IOC IRCTC JINDALSTEL JUBLFOOD LAURUSLABS LICHSGFIN LUPIN
MANAPPURAM MARICO MFSL MPHASIS MUTHOOTFIN NAUKRI NMDC OBEROIRLTY OFSS PAGEIND
PERSISTENT PETRONET PFC PIDILITIND PIIND PNB POLYCAB RECLTD SAIL SIEMENS SRF
SUNTV TATACHEM TATACOMM TATAPOWER TORNTPHARM TVSMOTOR UBL UPL VEDL VOLTAS
ZYDUSLIFE YESBANK PAYTM POLICYBZR DMART LODHA DIXON ASTRAL ABCAPITAL
""".split()


def load_symbols():
    """Use stocks.txt if present, else the built-in F&O list."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "stocks.txt")
    if os.path.exists(path):
        with open(path) as f:
            syms = [ln.strip().upper() for ln in f if ln.strip() and not ln.startswith("#")]
        if syms:
            print(f"Using {len(syms)} symbols from stocks.txt")
            return syms
    live = fetch_nse_fo_list()
    if live:
        print(f"Using NSE's official F&O list ({len(live)} stocks)")
        return live
    print("Could not reach NSE's list, using built-in F&O list")
    return sorted(set(DEFAULT_STOCKS))


def fetch_nse_fo_list():
    """Try to get today's official F&O stock list from NSE. Returns None on any failure."""
    try:
        import io
        import requests
        r = requests.get("https://nsearchives.nseindia.com/content/fo/fo_mktlots.csv",
                         headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
        r.raise_for_status()
        indices = {"NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY", "NIFTYNXT50"}
        syms = set()
        for line in io.StringIO(r.text):
            parts = [x.strip().upper() for x in line.split(",")]
            if len(parts) > 2 and parts[1] and parts[1] not in indices and parts[1] != "SYMBOL":
                if all(ch.isalnum() or ch in "&-" for ch in parts[1]):
                    syms.add(parts[1])
        return sorted(syms) if len(syms) >= 100 else None
    except Exception:
        return None


# ----------------------------------------------------------------------------
# 2. DATA DOWNLOAD
# ----------------------------------------------------------------------------
def download_prices(symbols, batch_size=40, period="2y"):
    """Return {symbol: DataFrame[Open, High, Low, Close, Volume]} from Yahoo Finance."""
    import yfinance as yf

    out = {}
    tickers = [s + ".NS" for s in symbols]
    for i in range(0, len(tickers), batch_size):
        batch = tickers[i:i + batch_size]
        print(f"  downloading {i + 1}-{i + len(batch)} of {len(tickers)} ...")
        try:
            data = yf.download(
                batch, period=period, interval="1d", group_by="ticker",
                auto_adjust=True, progress=False, threads=True,
            )
        except Exception as e:  # network hiccup: skip this batch, keep going
            print("   batch failed:", e)
            continue
        for t in batch:
            try:
                if isinstance(data.columns, pd.MultiIndex):
                    df = data[t].copy()
                else:  # single ticker
                    df = data.copy()
                df = df.dropna(subset=["Close"])
                if len(df) >= 60:
                    out[t[:-3]] = df[["Open", "High", "Low", "Close", "Volume"]]
            except Exception:
                pass
        time.sleep(1)
    return out


# ----------------------------------------------------------------------------
# 3. INDICATORS (written by hand, no extra libraries needed)
# ----------------------------------------------------------------------------
def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def rsi(close, n=14):
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def macd_hist(close):
    line = ema(close, 12) - ema(close, 26)
    signal = ema(line, 9)
    return line - signal


# ----------------------------------------------------------------------------
# 4. SCORING  (-100 very bearish ... +100 very bullish)
# ----------------------------------------------------------------------------
def score_stock(df):
    c, h, l, v = df["Close"], df["High"], df["Low"], df["Volume"]
    if len(c) < 60:
        return None

    e20, e50 = ema(c, 20), ema(c, 50)
    e200 = ema(c, 200) if len(c) >= 200 else None
    r = rsi(c)
    mh = macd_hist(c)
    vol_avg = v.rolling(20).mean()

    last, prev = c.iloc[-1], c.iloc[-2]
    day_chg = (last / prev - 1) * 100
    pts, why = 0, []

    # --- Trend (max +-30) ---
    t = 0
    t += 5 if last > e20.iloc[-1] else -5
    t += 10 if last > e50.iloc[-1] else -10
    if e200 is not None:
        t += 10 if last > e200.iloc[-1] else -10
    t += 5 if e20.iloc[-1] > e50.iloc[-1] else -5
    pts += t
    if t >= 20:
        why.append("strong uptrend")
    elif t <= -20:
        why.append("strong downtrend")

    # --- Momentum (max +-30) ---
    m = 0
    rv = r.iloc[-1]
    if 55 <= rv < 70:
        m += 10
    elif 70 <= rv < 80:
        m += 5
    elif 30 < rv <= 45:
        m -= 10
    elif 20 < rv <= 30:
        m -= 5
    hist_now, hist_prev = mh.iloc[-1], mh.iloc[-2]
    m += 10 if hist_now > 0 else -10
    m += 5 if hist_now > hist_prev else -5
    roc10 = (last / c.iloc[-11] - 1) * 100
    m += 5 if roc10 > 0 else -5
    pts += m
    if hist_now > 0 and hist_prev <= 0:
        why.append("MACD bullish cross")
    if hist_now < 0 and hist_prev >= 0:
        why.append("MACD bearish cross")
    if rv >= 70:
        why.append(f"RSI hot {rv:.0f}")
    if rv <= 30:
        why.append(f"RSI weak {rv:.0f}")

    # --- Breakout (max +-20) ---
    hi20 = h.iloc[-21:-1].max()
    lo20 = l.iloc[-21:-1].min()
    b = 0
    if last > hi20:
        b = 20
        why.append("20-day breakout")
    elif last < lo20:
        b = -20
        why.append("20-day breakdown")
    elif last >= hi20 * 0.98:
        b = 8
        why.append("near 20-day high")
    elif last <= lo20 * 1.02:
        b = -8
        why.append("near 20-day low")
    pts += b

    # --- Volume (max +-20) ---
    vr = v.iloc[-1] / vol_avg.iloc[-1] if vol_avg.iloc[-1] else 1
    vp = 0
    if vr >= 1.5:
        vp = 20 if day_chg > 0 else -20
        why.append(f"volume {vr:.1f}x")
    elif vr >= 1.2:
        vp = 10 if day_chg > 0 else -10
    pts += vp

    # --- Fresh breakout / breakdown in the last 3 sessions ---
    brk, brk_ago, brk_level, brk_vol = "", "", "", ""
    for k in range(3):
        end = len(c) - 1 - k
        if end < 21:
            break
        hi_k = h.iloc[end - 20:end].max()
        lo_k = l.iloc[end - 20:end].min()
        vr_k = v.iloc[end] / v.iloc[end - 20:end].mean() if v.iloc[end - 20:end].mean() else 1
        if c.iloc[end] > hi_k:
            brk, brk_ago, brk_level, brk_vol = "UP", k, round(hi_k, 2), round(vr_k, 2)
            break
        if c.iloc[end] < lo_k:
            brk, brk_ago, brk_level, brk_vol = "DOWN", k, round(lo_k, 2), round(vr_k, 2)
            break

    pts = int(max(-100, min(100, pts)))

    # --- Stop-loss and target from volatility (ATR) ---
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = float(tr.rolling(14).mean().iloc[-1])
    going_long = pts >= 0
    stop = last - 1.5 * atr if going_long else last + 1.5 * atr
    target = last + 3.0 * atr if going_long else last - 3.0 * atr
    label = "BULLISH" if pts >= 40 else "BEARISH" if pts <= -40 else "NEUTRAL"
    pat = best_pattern(df)
    return {
        "Score": pts, "Signal": label, "Close": round(last, 2),
        "Change%": round(day_chg, 2), "RSI": round(rv, 1),
        "VolRatio": round(vr, 2), "Why": ", ".join(why),
        "Breakout": brk, "BrkAgo": brk_ago, "BrkLevel": brk_level, "BrkVol": brk_vol,
        "Dir": "LONG" if going_long else "SHORT", "ATR%": round(atr / last * 100, 2),
        "StopLoss": round(stop, 2), "Target": round(target, 2), "Above50": bool(last > e50.iloc[-1]),
        "Pattern": pat["name"] if pat else "", "PatBias": pat["bias"] if pat else "",
        "PatStatus": pat["status"] if pat else "",
        "PatTarget": round(pat["target"], 2) if pat else "", "PatStop": round(pat["stop"], 2) if pat else "",
    }


# ----------------------------------------------------------------------------
# 4b. NEWS  (free RSS feeds, headline sentiment matched to stocks)
# ----------------------------------------------------------------------------
NAMES = {
"RELIANCE":"reliance industries|reliance|ril","TCS":"tcs|tata consultancy","HDFCBANK":"hdfc bank",
"ICICIBANK":"icici bank","INFY":"infosys","SBIN":"sbi|state bank of india","BHARTIARTL":"bharti airtel|airtel",
"ITC":"itc","LT":"larsen|l&t","KOTAKBANK":"kotak mahindra bank|kotak bank","AXISBANK":"axis bank",
"HINDUNILVR":"hindustan unilever|hul","BAJFINANCE":"bajaj finance","MARUTI":"maruti suzuki|maruti",
"SUNPHARMA":"sun pharma","TITAN":"titan","ULTRACEMCO":"ultratech cement|ultratech","ASIANPAINT":"asian paints",
"NTPC":"ntpc","POWERGRID":"power grid","ONGC":"ongc","TATAMOTORS":"tata motors","TATASTEEL":"tata steel",
"JSWSTEEL":"jsw steel","ADANIENT":"adani enterprises","ADANIPORTS":"adani ports","COALINDIA":"coal india",
"WIPRO":"wipro","HCLTECH":"hcl tech|hcltech","TECHM":"tech mahindra","NESTLEIND":"nestle india",
"BAJAJFINSV":"bajaj finserv","BRITANNIA":"britannia","CIPLA":"cipla","DRREDDY":"dr reddy",
"DIVISLAB":"divi's lab|divis lab","EICHERMOT":"eicher motors|royal enfield","HEROMOTOCO":"hero motocorp",
"HINDALCO":"hindalco","GRASIM":"grasim","INDUSINDBK":"indusind bank","APOLLOHOSP":"apollo hospitals",
"BPCL":"bpcl|bharat petroleum","TATACONSUM":"tata consumer","SBILIFE":"sbi life","HDFCLIFE":"hdfc life",
"M&M":"mahindra & mahindra|mahindra and mahindra|m&m","BAJAJ-AUTO":"bajaj auto","SHRIRAMFIN":"shriram finance",
"LTIM":"ltimindtree|lti mindtree","TRENT":"trent","BEL":"bharat electronics","HAL":"hindustan aeronautics",
"ABB":"abb india","ACC":"acc cement|acc ltd","AMBUJACEM":"ambuja cement","AUROPHARMA":"aurobindo pharma",
"BANDHANBNK":"bandhan bank","BANKBARODA":"bank of baroda","BERGEPAINT":"berger paints","BIOCON":"biocon",
"BOSCHLTD":"bosch","CANBK":"canara bank","CHOLAFIN":"cholamandalam","COFORGE":"coforge","COLPAL":"colgate",
"CONCOR":"container corporation|concor","CUMMINSIND":"cummins india","DABUR":"dabur","DLF":"dlf",
"ESCORTS":"escorts kubota|escorts","FEDERALBNK":"federal bank","GAIL":"gail","GLENMARK":"glenmark",
"GODREJCP":"godrej consumer","GODREJPROP":"godrej properties","HAVELLS":"havells","HDFCAMC":"hdfc amc",
"ICICIGI":"icici lombard","ICICIPRULI":"icici prudential life","IDFCFIRSTB":"idfc first bank",
"IEX":"indian energy exchange","IGL":"indraprastha gas","INDHOTEL":"indian hotels","INDIGO":"indigo|interglobe",
"IOC":"indian oil","IRCTC":"irctc","JINDALSTEL":"jindal steel","JUBLFOOD":"jubilant foodworks",
"LAURUSLABS":"laurus labs","LICHSGFIN":"lic housing","LUPIN":"lupin","MANAPPURAM":"manappuram","MARICO":"marico",
"MFSL":"max financial","MPHASIS":"mphasis","MUTHOOTFIN":"muthoot finance","NAUKRI":"info edge|naukri",
"NMDC":"nmdc","OBEROIRLTY":"oberoi realty","OFSS":"oracle financial","PAGEIND":"page industries",
"PERSISTENT":"persistent systems","PETRONET":"petronet","PFC":"power finance corporation|pfc",
"PIDILITIND":"pidilite","PIIND":"pi industries","PNB":"punjab national bank|pnb","POLYCAB":"polycab",
"RECLTD":"rec ltd|rural electrification","SAIL":"steel authority|sail ltd","SIEMENS":"siemens","SRF":"srf",
"SUNTV":"sun tv","TATACHEM":"tata chemicals","TATACOMM":"tata communications","TATAPOWER":"tata power",
"TORNTPHARM":"torrent pharma","TVSMOTOR":"tvs motor","UBL":"united breweries","UPL":"upl","VEDL":"vedanta",
"VOLTAS":"voltas","ZYDUSLIFE":"zydus","YESBANK":"yes bank","PAYTM":"paytm|one97",
"POLICYBZR":"policybazaar|pb fintech","DMART":"dmart|avenue supermarts","LODHA":"lodha|macrotech",
"DIXON":"dixon technologies","ASTRAL":"astral","ABCAPITAL":"aditya birla capital",
}

BUSINESS_FEEDS = [
    "https://news.google.com/rss/headlines/section/topic/BUSINESS?hl=en-IN&gl=IN&ceid=IN:en",
    "https://economictimes.indiatimes.com/markets/stocks/rssfeeds/2146842.cms",
    "https://economictimes.indiatimes.com/news/company/corporate-trends/rssfeeds/13357555.cms",
    "https://www.moneycontrol.com/rss/business.xml",
    "https://www.moneycontrol.com/rss/marketreports.xml",
    "https://www.business-standard.com/rss/markets-106.rss",
    "https://www.livemint.com/rss/markets",
]

POSITIVE = ["surge", "surges", "surged", "jump", "jumps", "jumped", "rally", "rallies", "rallied", "soar", "soars",
            "soared", "gain", "gains", "gained", "record high", "all-time high", "beat", "beats", "beats estimates",
            "profit rises", "profit jumps", "profit up", "profit surges", "net profit rose", "order win",
            "wins order", "bags order", "secures order", "bags", "upgrade", "upgrades", "upgraded", "buy rating",
            "target raised", "raises target", "outperform", "approval", "approved", "dividend", "bonus", "buyback",
            "strong results", "strong demand", "growth", "expands", "expansion", "partnership", "tie-up",
            "turnaround", "positive", "rises", "rose", "climbs", "boost", "bullish", "top pick", "accumulate"]
NEGATIVE = ["fall", "falls", "fell", "slump", "slumps", "plunge", "plunges", "plunged", "tumble", "tumbles",
            "crash", "crashes", "drop", "drops", "dropped", "loss", "losses", "miss", "misses", "missed",
            "downgrade", "downgrades", "downgraded", "sell rating", "target cut", "cuts target", "underperform",
            "probe", "fraud", "penalty", "fined", "raid", "raids", "default", "defaults", "resigns", "resigned",
            "resignation", "recall", "banned", "weak", "decline", "declines", "declined", "layoffs",
            "show-cause", "lawsuit", "concern", "concerns", "slowdown", "bearish", "negative", "warning",
            "shutdown", "halt", "halted"]

import re as _re
_POS_RE = _re.compile(r"(?<![a-z0-9])(?:" + "|".join(_re.escape(w) for w in POSITIVE) + r")(?![a-z0-9])")
_NEG_RE = _re.compile(r"(?<![a-z0-9])(?:" + "|".join(_re.escape(w) for w in NEGATIVE) + r")(?![a-z0-9])")


def _clean(t):
    import re
    return re.sub(r"\s+", " ", t.lower())


def headline_sentiment(title):
    """+ve number = good news, -ve = bad news (capped at +-2)."""
    t = _clean(title)
    pos = len(_POS_RE.findall(t))
    neg = len(_NEG_RE.findall(t))
    return max(-2, min(2, pos - neg))


def _fetch_rss(url, timeout=15):
    """Return list of headline strings from an RSS feed; [] on any problem."""
    try:
        import requests
        import xml.etree.ElementTree as ET
        r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=timeout)
        r.raise_for_status()
        root = ET.fromstring(r.content)
        return [(it.findtext("title") or "").strip() for it in root.iter("item") if it.findtext("title")]
    except Exception:
        return []


def fetch_general_news():
    heads, ok = [], 0
    for u in BUSINESS_FEEDS:
        got = _fetch_rss(u)
        ok += 1 if got else 0
        heads += got
    print(f"  news: {len(heads)} headlines from {ok}/{len(BUSINESS_FEEDS)} feeds")
    return heads


def fetch_stock_news(symbol):
    from urllib.parse import quote_plus
    alias = NAMES.get(symbol, symbol.lower()).split("|")[0]
    q = quote_plus(f'"{alias}" share OR stock when:3d')
    return _fetch_rss(f"https://news.google.com/rss/search?q={q}&hl=en-IN&gl=IN&ceid=IN:en")


def match_headlines(headlines, symbol):
    import re
    aliases = NAMES.get(symbol, symbol.lower()).split("|")
    pats = [re.compile(r"(?<![a-z0-9])" + re.escape(a.lower()) + r"(?![a-z0-9])") for a in aliases]
    return [h for h in headlines if any(p.search(h.lower()) for p in pats)]


def add_news(results):
    """Add NewsScore / NewsCount / Headline columns to the results table."""
    results["NewsScore"], results["NewsCount"], results["Headline"] = 0, 0, ""
    general = fetch_general_news()
    # extra per-stock searches for the stocks that matter most (best/worst charts + breakouts)
    focus = set(results.sort_values("Score", ascending=False).head(25).index)
    focus |= set(results.sort_values("Score").head(25).index)
    focus |= set(results[results["Breakout"] != ""].index)
    focus = list(focus)[:70]
    per_stock = {}
    for sym in focus:
        per_stock[sym] = fetch_stock_news(sym)
        time.sleep(0.4)
    got_any = bool(general) or any(per_stock.values())
    for sym in results.index:
        heads = match_headlines(general, sym) + per_stock.get(sym, [])
        heads = list(dict.fromkeys(heads))  # remove duplicates, keep order
        if not heads:
            continue
        scored = sorted(((headline_sentiment(h), h) for h in heads), key=lambda x: -abs(x[0]))
        total = sum(sc for sc, _ in scored)
        results.at[sym, "NewsScore"] = int(total)
        results.at[sym, "NewsCount"] = len(heads)
        results.at[sym, "Headline"] = scored[0][1][:140]
    return results, got_any


def news_picks(results):
    """Stocks where news and chart agree."""
    good = results[(results["NewsScore"] >= 2) & (results["Score"] >= 20)].copy()
    good["Combined"] = good["Score"] + 10 * good["NewsScore"]
    bad = results[(results["NewsScore"] <= -2) & (results["Score"] <= -20)].copy()
    bad["Combined"] = bad["Score"] + 10 * bad["NewsScore"]
    return good.sort_values("Combined", ascending=False).head(15), bad.sort_values("Combined").head(15)


# ----------------------------------------------------------------------------
# 4c. MARKET TREND (Nifty) AND SECTOR STRENGTH
# ----------------------------------------------------------------------------
_SECTOR_LISTS = {
    "Banks": "HDFCBANK ICICIBANK SBIN KOTAKBANK AXISBANK INDUSINDBK BANDHANBNK BANKBARODA CANBK FEDERALBNK IDFCFIRSTB PNB YESBANK",
    "Financials": "BAJFINANCE BAJAJFINSV SHRIRAMFIN CHOLAFIN LICHSGFIN MANAPPURAM MUTHOOTFIN MFSL SBILIFE HDFCLIFE ICICIGI ICICIPRULI HDFCAMC PFC RECLTD ABCAPITAL POLICYBZR PAYTM IEX",
    "IT": "TCS INFY WIPRO HCLTECH TECHM LTIM COFORGE MPHASIS PERSISTENT OFSS NAUKRI",
    "Auto": "MARUTI TATAMOTORS M&M BAJAJ-AUTO EICHERMOT HEROMOTOCO TVSMOTOR ESCORTS BOSCHLTD",
    "Pharma": "SUNPHARMA CIPLA DRREDDY DIVISLAB AUROPHARMA BIOCON GLENMARK LAURUSLABS LUPIN TORNTPHARM ZYDUSLIFE APOLLOHOSP",
    "FMCG": "HINDUNILVR ITC NESTLEIND BRITANNIA TATACONSUM COLPAL DABUR GODREJCP MARICO UBL",
    "Metals and Mining": "TATASTEEL JSWSTEEL HINDALCO COALINDIA JINDALSTEL NMDC SAIL VEDL",
    "Oil, Gas, Energy": "RELIANCE ONGC BPCL IOC GAIL PETRONET IGL",
    "Power": "NTPC POWERGRID TATAPOWER",
    "Infra and Capital Goods": "LT ADANIENT ADANIPORTS ABB SIEMENS HAVELLS POLYCAB CUMMINSIND BEL HAL CONCOR VOLTAS DIXON ASTRAL",
    "Cement and Paints": "ULTRACEMCO AMBUJACEM ACC GRASIM ASIANPAINT BERGEPAINT PIDILITIND",
    "Realty": "DLF GODREJPROP OBEROIRLTY LODHA",
    "Consumer and Retail": "TITAN TRENT DMART PAGEIND JUBLFOOD INDHOTEL IRCTC INDIGO SUNTV",
    "Telecom": "BHARTIARTL TATACOMM",
    "Chemicals": "SRF PIIND UPL TATACHEM",
}
SECTORS = {sym: sec for sec, names in _SECTOR_LISTS.items() for sym in names.split()}


def fetch_nifty():
    """Nifty 50 daily candles, or None if unavailable."""
    try:
        import yfinance as yf
        df = yf.download("^NSEI", period="2y", interval="1d", auto_adjust=True, progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.dropna(subset=["Close"])
        return df if len(df) >= 210 else None
    except Exception:
        return None


def market_overview(results, nifty):
    """Nifty trend + breadth + strongest/weakest sectors. Returns dict or None."""
    out = {}
    if nifty is not None:
        c = nifty["Close"]
        e50, e200 = ema(c, 50), ema(c, 200)
        last = float(c.iloc[-1])
        chg = (last / float(c.iloc[-2]) - 1) * 100
        r = float(rsi(c).iloc[-1])
        if last > e50.iloc[-1] and e50.iloc[-1] > e200.iloc[-1]:
            label = "BULLISH"
        elif last < e50.iloc[-1] and e50.iloc[-1] < e200.iloc[-1]:
            label = "BEARISH"
        else:
            label = "SIDEWAYS"
        out["label"] = label
        out["detail"] = (f"Nifty {last:,.0f} ({chg:+.1f}% today), "
                         f"{'above' if last > e50.iloc[-1] else 'below'} 50-day and "
                         f"{'above' if last > e200.iloc[-1] else 'below'} 200-day average, RSI {r:.0f}")
    else:
        out["label"], out["detail"] = "UNKNOWN", "Nifty data not available"
    out["breadth"] = round(float(results["Above50"].mean()) * 100)
    out["n_bull"] = int((results["Score"] >= 40).sum())
    out["n_bear"] = int((results["Score"] <= -40).sum())

    sec = results.assign(Sector=[SECTORS.get(s, "Other") for s in results.index])
    g = sec[sec["Sector"] != "Other"].groupby("Sector").agg(Score=("Score", "mean"), Day=("Change%", "mean"), N=("Score", "size"))
    g = g[g["N"] >= 3].sort_values("Score", ascending=False)
    out["strong"] = [(k, round(v.Score), round(v.Day, 1)) for k, v in g.head(3).iterrows()]
    out["weak"] = [(k, round(v.Score), round(v.Day, 1)) for k, v in g.tail(3).iloc[::-1].iterrows()]
    return out


def market_text(m):
    if not m:
        return ""
    t = (f"MARKET: Nifty trend {m['label']}\n{m['detail']}\n"
         f"{m['breadth']}% of F&O stocks above their 50-day average; {m['n_bull']} bullish, {m['n_bear']} bearish signals\n")
    t += "Strong sectors: " + ", ".join(f"{k} ({sc:+d})" for k, sc, _ in m["strong"]) + "\n"
    t += "Weak sectors: " + ", ".join(f"{k} ({sc:+d})" for k, sc, _ in m["weak"]) + "\n"
    if m["label"] == "BEARISH":
        t += "Caution: market is in a downtrend, so bullish picks are riskier than usual.\n"
    elif m["label"] == "BULLISH":
        t += "Market is in an uptrend, which helps bullish picks. Be careful with shorts.\n"
    return t


def fo_ideas(results, mkt, n=5):
    """A short list of F&O trade ideas: strongest chart + breakout + volume + news + market agreement."""
    d = results.copy()
    d = d[d["Score"].abs() >= 50]
    if d.empty:
        return d
    sign = d["Score"].apply(lambda x: 1 if x >= 0 else -1)
    rank = d["Score"].abs().astype(float)
    brk_ago = pd.to_numeric(d["BrkAgo"], errors="coerce").fillna(9)
    brk_vol = pd.to_numeric(d["BrkVol"], errors="coerce").fillna(0)
    same_dir = ((d["Breakout"] == "UP") & (sign > 0)) | ((d["Breakout"] == "DOWN") & (sign < 0))
    rank += same_dir * (brk_ago.eq(0) * 15 + brk_ago.between(1, 2) * 8 + (brk_vol >= 1.5) * 10)
    if "NewsScore" in d.columns:
        rank += (d["NewsScore"] * sign).clip(-2, 2) * 5
    pb = d["PatBias"].map({"BULL": 1, "BEAR": -1}).fillna(0)
    pst = d["PatStatus"].map({"breakout": 12, "forming": 5, "candle": 3}).fillna(0)
    rank += (pb == sign) * pst - ((pb == -sign) & (pst >= 5)) * 8
    label = (mkt or {}).get("label", "UNKNOWN")
    if label == "BULLISH":
        rank += sign * 5
    elif label == "BEARISH":
        rank -= sign * 5
    d["Rank"] = rank
    d = d.sort_values("Rank", ascending=False).head(n).copy()
    has_pat = d["Pattern"] != ""
    d.loc[has_pat, "Why"] = d.loc[has_pat, "Why"] + ", pattern: " + d.loc[has_pat, "Pattern"] + " (" + d.loc[has_pat, "PatStatus"] + ")"
    d["Idea"] = d["Dir"].map({"LONG": "Buy CALL / long futures", "SHORT": "Buy PUT / short futures"})
    d["ToSL%"] = ((d["StopLoss"] - d["Close"]).abs() / d["Close"] * 100).round(1)
    d["ToTarget%"] = ((d["Target"] - d["Close"]).abs() / d["Close"] * 100).round(1)
    return d


def pattern_list(results, n=10):
    """Stocks with a chart pattern, most reliable status first, chart-score-agreeing first."""
    d = results[results["Pattern"] != ""].copy()
    if d.empty:
        return d
    d["_st"] = d["PatStatus"].map({"breakout": 3, "forming": 2, "candle": 1})
    d["_agree"] = ((d["PatBias"] == "BULL") & (d["Score"] > 0)) | ((d["PatBias"] == "BEAR") & (d["Score"] < 0))
    d["_abs"] = d["Score"].abs()
    d = d.sort_values(["_st", "_agree", "_abs"], ascending=False).head(n)
    return d.drop(columns=["_st", "_agree", "_abs"])


# ----------------------------------------------------------------------------
# 5. REPORT
# ----------------------------------------------------------------------------
def build_html(bull, bear, total, stamp, brk_up, brk_dn, news_up=None, news_dn=None, news_ok=False, mkt=None, fo=None, pat=None):
    def table(df, colour):
        rows = ""
        for sym, r in df.iterrows():
            rows += (
                f"<tr><td><b>{sym}</b></td><td style='color:{colour};font-weight:600'>{r['Score']}</td>"
                f"<td>{r['Close']}</td><td>{r['Change%']}%</td><td>{r['RSI']}</td>"
                f"<td>{r['VolRatio']}x</td><td>{r['StopLoss']}</td><td>{r['Target']}</td><td>{r['Why']}</td></tr>"
            )
        return (
            "<table><tr><th>Stock</th><th>Score</th><th>Close</th><th>Day</th>"
            f"<th>RSI</th><th>Volume</th><th>Stop-loss</th><th>Target</th><th>Why</th></tr>{rows}</table>"
        )

    def brk_table(df, colour, word):
        if not len(df):
            return "<p>None in the last 3 sessions.</p>"
        rows = ""
        for sym, r in df.iterrows():
            when = "Today" if r["BrkAgo"] == 0 else f"{int(r['BrkAgo'])} day(s) ago"
            strong = " (high volume)" if r["BrkVol"] >= 1.5 else ""
            rows += (
                f"<tr><td><b>{sym}</b></td><td style='color:{colour};font-weight:600'>{word}</td>"
                f"<td>{when}</td><td>{r['BrkLevel']}</td><td>{r['Close']}</td>"
                f"<td>{r['BrkVol']}x{strong}</td><td>{r['Score']}</td></tr>"
            )
        return (
            "<table><tr><th>Stock</th><th>Type</th><th>When</th><th>Level broken</th>"
            f"<th>Close</th><th>Volume</th><th>Score</th></tr>{rows}</table>"
        )

    def news_table(df, colour):
        if df is None or not len(df):
            return "<p>No stock has both matching news and chart today.</p>"
        rows = ""
        for sym, r in df.iterrows():
            rows += (
                f"<tr><td><b>{sym}</b></td><td style='color:{colour};font-weight:600'>{int(r['NewsScore']):+d}</td>"
                f"<td>{int(r['Score']):+d}</td><td>{r['Close']}</td><td>{int(r['NewsCount'])}</td>"
                f"<td>{r['Headline']}</td></tr>"
            )
        return (
            "<table><tr><th>Stock</th><th>News</th><th>Chart</th><th>Close</th><th>Stories</th>"
            f"<th>Top headline</th></tr>{rows}</table>"
        )

    news_html = ""
    if news_ok:
        news_html = (
            f'<h2 style="color:#12805c">News + chart agree: positive ({len(news_up)})</h2>{news_table(news_up, "#12805c")}'
            f'<h2 style="color:#c0392b">News + chart agree: negative ({len(news_dn)})</h2>{news_table(news_dn, "#c0392b")}'
            '<div class="note">News score adds up simple keyword sentiment of recent business headlines '
            'that mention the company (positive words minus negative words). It is rough: a computer reads headlines, '
            'not the full story. Always read the actual news before acting.</div>'
        )
    else:
        news_html = '<h2>News</h2><p>News feeds could not be reached this run.</p>'

    mkt_html = ""
    if mkt:
        colour = {"BULLISH": "#12805c", "BEARISH": "#c0392b"}.get(mkt["label"], "#8a6d00")
        strong = ", ".join(f"{k} ({sc:+d})" for k, sc, _ in mkt["strong"])
        weak = ", ".join(f"{k} ({sc:+d})" for k, sc, _ in mkt["weak"])
        mkt_html = (
            f'<div style="background:#fff;border-left:6px solid {colour};padding:12px 16px;margin-top:16px;'
            f'box-shadow:0 1px 3px rgba(0,0,0,.08)"><b style="color:{colour}">Market trend: {mkt["label"]}</b><br>'
            f'{mkt["detail"]}<br>{mkt["breadth"]}% of F&amp;O stocks are above their 50-day average. '
            f'{mkt["n_bull"]} bullish and {mkt["n_bear"]} bearish signals today.<br>'
            f'<b>Strongest sectors:</b> {strong}<br><b>Weakest sectors:</b> {weak}</div>'
        )

    fo_html = ""
    if fo is not None and len(fo):
        rows = ""
        for sym, r in fo.iterrows():
            colour = "#12805c" if r["Dir"] == "LONG" else "#c0392b"
            rows += (f"<tr><td><b>{sym}</b></td><td style='color:{colour};font-weight:600'>{r['Idea']}</td>"
                     f"<td>{r['Close']}</td><td>{r['StopLoss']} ({r['ToSL%']}%)</td>"
                     f"<td>{r['Target']} ({r['ToTarget%']}%)</td><td>{r['Why']}</td></tr>")
        fo_html = ('<h2>Top F&amp;O ideas (a starting point, not a rule)</h2><table><tr><th>Stock</th><th>Idea</th>'
                   '<th>Price</th><th>Stop-loss</th><th>Target</th><th>Why</th></tr>' + rows + '</table>')

    pat_html = ""
    if pat is not None and len(pat):
        rows = ""
        for sym, r in pat.iterrows():
            colour = "#12805c" if r["PatBias"] == "BULL" else "#c0392b"
            rows += (f"<tr><td><b>{sym}</b></td><td style='color:{colour};font-weight:600'>{r['Pattern']}"
                     f" ({'bullish' if r['PatBias'] == 'BULL' else 'bearish'})</td><td>{r['PatStatus']}</td>"
                     f"<td>{r['Close']}</td><td>{r['PatTarget']}</td><td>{r['PatStop']}</td></tr>")
        pat_html = ('<h2>Chart patterns spotted</h2><table><tr><th>Stock</th><th>Pattern</th><th>Status</th>'
                    '<th>Price</th><th>Usual target</th><th>Invalidated if price goes past</th></tr>' + rows +
                    '</table><div class="note">breakout = price just broke the key level; forming = pattern is in place and '
                    'price is near the trigger; candle = candlestick reversal on the latest candle. The target is the '
                    'pattern\'s usual measured move, not a promise.</div>')

    return f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Stock Scanner</title>
<style>
body{{font-family:Segoe UI,Arial,sans-serif;margin:24px;background:#f6f7f9;color:#1d2330}}
h1{{margin-bottom:0}} .sub{{color:#667;margin-top:4px}}
h2{{margin-top:32px}} table{{border-collapse:collapse;width:100%;background:#fff;
box-shadow:0 1px 3px rgba(0,0,0,.08);border-radius:8px;overflow:hidden}}
th,td{{padding:9px 12px;text-align:left;border-bottom:1px solid #eef0f3;font-size:14px}}
th{{background:#eef0f3}} .note{{margin-top:28px;color:#889;font-size:12px}}
</style></head><body>
<h1>Stock Scanner</h1>
<div class="sub">{stamp} &middot; {total} stocks scanned &middot; daily charts</div>
{mkt_html}
{fo_html}
{pat_html}
<h2 style="color:#12805c">Bullish (top {len(bull)})</h2>{table(bull, '#12805c')}
<h2 style="color:#c0392b">Bearish (top {len(bear)})</h2>{table(bear, '#c0392b')}
<h2 style="color:#12805c">Fresh bullish breakouts ({len(brk_up)})</h2>{brk_table(brk_up, '#12805c', 'BREAKOUT')}
<h2 style="color:#c0392b">Fresh bearish breakdowns ({len(brk_dn)})</h2>{brk_table(brk_dn, '#c0392b', 'BREAKDOWN')}
{news_html}
<div class="note">Stop-loss = 1.5 x the stock's average daily range (ATR) from the close; target = 3 x ATR (reward is twice the risk).
For bearish picks the levels are mirrored (short side). These are starting suggestions, not guarantees.</div>
<div class="note">Breakout = close above the previous 20-day high; breakdown = close below the previous 20-day low.
Volume of 1.5x or more means more people took part, which makes the move more reliable.<br>Rule-based signals from trend, momentum, breakout and volume.
Not financial advice and not a guarantee. Always check the chart and use a stop-loss.</div>
</body></html>"""


# ----------------------------------------------------------------------------
# 5b. TELEGRAM ALERT (optional, used for the daily auto-run)
# ----------------------------------------------------------------------------
def send_telegram(bull, bear, total, data_date, html_path, brk_up, brk_dn, news_up=None, news_dn=None, mkt=None, fo=None, pat=None):
    token = os.environ.get("TELEGRAM_TOKEN")
    chat = os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat:
        return
    import requests

    def lines(df):
        return "\n".join(f"{s}  {r['Score']:+d}  {r['Close']}  SL {r['StopLoss']}  T {r['Target']}"
                         for s, r in df.head(10).iterrows()) or "none"

    def brk_lines(df):
        out = []
        for sym, r in df.head(10).iterrows():
            when = "today" if r["BrkAgo"] == 0 else f"{int(r['BrkAgo'])}d ago"
            hv = " HV" if r["BrkVol"] >= 1.5 else ""
            out.append(f"{sym}  {r['Close']}  broke {r['BrkLevel']} ({when}{hv})")
        return "\n".join(out) or "none"

    def news_lines(df):
        if df is None or not len(df):
            return "none"
        return "\n".join(f"{s}  news {int(r['NewsScore']):+d}  chart {int(r['Score']):+d}  {r['Close']}"
                         for s, r in df.head(8).iterrows())

    def fo_lines(df):
        if df is None or not len(df):
            return "none today"
        out = []
        for sym, r in df.iterrows():
            out.append(f"{sym}: {r['Idea']}\n   price {r['Close']}  SL {r['StopLoss']} ({r['ToSL%']}%)  Target {r['Target']} ({r['ToTarget%']}%)")
        return "\n".join(out)

    text = (f"Stock Scanner - data as of {data_date}\n{total} stocks scanned\n\n{market_text(mkt)}\n"
            f"TOP F&O IDEAS (starting points, not rules)\n{fo_lines(fo)}\n\n"
            f"BULLISH\n{lines(bull)}\n\nBEARISH\n{lines(bear)}\n\n"
            f"BULLISH BREAKOUTS\n{brk_lines(brk_up)}\n\nBEARISH BREAKDOWNS\n{brk_lines(brk_dn)}\n\n"
            f"GOOD NEWS + GOOD CHART\n{news_lines(news_up)}\n\nBAD NEWS + WEAK CHART\n{news_lines(news_dn)}\n\n"
            "Rule-based signals, not advice. Check the chart first.")[:4000]
    base = f"https://api.telegram.org/bot{token}"
    try:
        requests.post(f"{base}/sendMessage", data={"chat_id": chat, "text": text}, timeout=30)
        if pat is not None and len(pat):
            names = {"BULL": "bullish", "BEAR": "bearish"}
            lines = ["CHART PATTERNS SPOTTED (usual outcome = measured-move target)\n"]
            for sym, r in pat.iterrows():
                lines.append(f"{sym}: {r['Pattern']} ({names[r['PatBias']]}, {r['PatStatus']})\n"
                             f"   price {r['Close']}  target {r['PatTarget']}  fails if past {r['PatStop']}")
            lines.append("\nbreakout = key level just broken; forming = near trigger; candle = candlestick signal. "
                         "Patterns found by rules can be wrong, so check the chart.")
            requests.post(f"{base}/sendMessage", data={"chat_id": chat, "text": "\n".join(lines)[:4000]}, timeout=30)
        with open(html_path, "rb") as f:
            requests.post(f"{base}/sendDocument", data={"chat_id": chat},
                          files={"document": ("Stock_Scanner_Report.pdf", f)}, timeout=60)
        print("Telegram alert sent.")
    except Exception as e:
        print("Telegram failed:", e)


# ----------------------------------------------------------------------------
# 6. MAIN
# ----------------------------------------------------------------------------
def main():
    symbols = load_symbols()
    print(f"Scanning {len(symbols)} stocks (live data from Yahoo Finance) ...")
    prices = download_prices(symbols)
    if not prices:
        print("\nNo data downloaded. Check your internet connection and that yfinance is installed:")
        print("   python -m pip install --upgrade yfinance")
        return

    data_date = max(df.index[-1] for df in prices.values()).strftime("%d %b %Y")
    age_days = (pd.Timestamp.today().normalize() - max(df.index[-1] for df in prices.values()).normalize()).days
    if age_days > 4:
        print(f"Latest data is from {data_date} ({age_days} days old). Skipping, market data looks stale.")
        return

    rows = {}
    for sym, df in prices.items():
        res = score_stock(df)
        if res:
            rows[sym] = res
    results = pd.DataFrame.from_dict(rows, orient="index").sort_values("Score", ascending=False)
    results.index.name = "Stock"

    results, news_ok = add_news(results)
    news_up, news_dn = news_picks(results) if news_ok else (None, None)

    results["Sector"] = [SECTORS.get(x, "Other") for x in results.index]
    mkt = market_overview(results, fetch_nifty())
    fo = fo_ideas(results, mkt)
    pats = pattern_list(results)

    folder = os.path.dirname(os.path.abspath(__file__))
    results.to_csv(os.path.join(folder, "results.csv"))

    top = 20
    bull = results[results["Score"] >= 40].head(top)
    bear = results[results["Score"] <= -40].sort_values("Score").head(top)
    brk_up = results[results["Breakout"] == "UP"].sort_values(["BrkAgo", "BrkVol"], ascending=[True, False]).head(30)
    brk_dn = results[results["Breakout"] == "DOWN"].sort_values(["BrkAgo", "BrkVol"], ascending=[True, False]).head(30)
    stamp = f"Data as of {data_date} (run {datetime.now().strftime('%d %b %Y, %I:%M %p')})"
    html_path = os.path.join(folder, "report.pdf")   # (variable name kept; this is the PDF file)
    build_pdf(html_path, stamp, len(results), mkt, fo, pats, bull, bear, brk_up, brk_dn, news_up, news_dn, news_ok)

    cols = ["Score", "Close", "StopLoss", "Target", "RSI", "Why"]
    print("\n" + market_text(mkt))
    print("\n=== CHART PATTERNS ===")
    print(pats[["Pattern", "PatBias", "PatStatus", "Close", "PatTarget", "PatStop"]].to_string() if len(pats) else "none")
    print("\n=== TOP F&O IDEAS ===")
    print(fo[["Idea", "Close", "StopLoss", "Target", "Why"]].to_string() if len(fo) else "none today")
    print(f"\n=== BULLISH ({len(bull)}) ===")
    print(bull[cols].to_string() if len(bull) else "none today")
    print(f"\n=== BEARISH ({len(bear)}) ===")
    print(bear[cols].to_string() if len(bear) else "none today")
    bcols = ["Close", "BrkLevel", "BrkAgo", "BrkVol"]
    print(f"\n=== FRESH BULLISH BREAKOUTS ({len(brk_up)}) ===")
    print(brk_up[bcols].to_string() if len(brk_up) else "none")
    print(f"\n=== FRESH BEARISH BREAKDOWNS ({len(brk_dn)}) ===")
    print(brk_dn[bcols].to_string() if len(brk_dn) else "none")
    if news_ok and news_up is not None:
        ncols = ["Score", "NewsScore", "Close", "Headline"]
        print(f"\n=== GOOD NEWS + GOOD CHART ({len(news_up)}) ===")
        print(news_up[ncols].to_string() if len(news_up) else "none")
        print(f"\n=== BAD NEWS + WEAK CHART ({len(news_dn)}) ===")
        print(news_dn[ncols].to_string() if len(news_dn) else "none")
    print(f"\nScanned {len(results)} stocks. Saved results.csv and report.pdf in {folder}")
    send_telegram(bull, bear, len(results), data_date, html_path, brk_up, brk_dn, news_up, news_dn, mkt, fo, pats)
    if not os.environ.get("CI"):
        webbrowser.open("file://" + html_path)  # opens the PDF


if __name__ == "__main__":
    main()
