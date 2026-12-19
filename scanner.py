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
    report.html        nicely formatted Bullish / Bearish lists (opens automatically)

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
def download_prices(symbols, batch_size=40):
    """Return {symbol: DataFrame[Open, High, Low, Close, Volume]} from Yahoo Finance."""
    import yfinance as yf

    out = {}
    tickers = [s + ".NS" for s in symbols]
    for i in range(0, len(tickers), batch_size):
        batch = tickers[i:i + batch_size]
        print(f"  downloading {i + 1}-{i + len(batch)} of {len(tickers)} ...")
        try:
            data = yf.download(
                batch, period="2y", interval="1d", group_by="ticker",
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


def demo_prices(symbols):
    """Fake random-walk data so you can test the program without internet."""
    rng = np.random.default_rng(42)
    out = {}
    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=500)
    for s in symbols:
        drift = rng.normal(0, 0.0007)
        close = 100 * np.exp(np.cumsum(rng.normal(drift, 0.015, len(idx))))
        high = close * (1 + rng.uniform(0, 0.015, len(idx)))
        low = close * (1 - rng.uniform(0, 0.015, len(idx)))
        opn = close * (1 + rng.normal(0, 0.005, len(idx)))
        vol = rng.integers(5e5, 5e6, len(idx)).astype(float)
        out[s] = pd.DataFrame({"Open": opn, "High": high, "Low": low, "Close": close, "Volume": vol}, index=idx)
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
    label = "BULLISH" if pts >= 40 else "BEARISH" if pts <= -40 else "NEUTRAL"
    return {
        "Score": pts, "Signal": label, "Close": round(last, 2),
        "Change%": round(day_chg, 2), "RSI": round(rv, 1),
        "VolRatio": round(vr, 2), "Why": ", ".join(why),
        "Breakout": brk, "BrkAgo": brk_ago, "BrkLevel": brk_level, "BrkVol": brk_vol,
    }


# ----------------------------------------------------------------------------
# 5. REPORT
# ----------------------------------------------------------------------------
def build_html(bull, bear, total, stamp, brk_up, brk_dn):
    def table(df, colour):
        rows = ""
        for sym, r in df.iterrows():
            rows += (
                f"<tr><td><b>{sym}</b></td><td style='color:{colour};font-weight:600'>{r['Score']}</td>"
                f"<td>{r['Close']}</td><td>{r['Change%']}%</td><td>{r['RSI']}</td>"
                f"<td>{r['VolRatio']}x</td><td>{r['Why']}</td></tr>"
            )
        return (
            "<table><tr><th>Stock</th><th>Score</th><th>Close</th><th>Day</th>"
            f"<th>RSI</th><th>Volume</th><th>Why</th></tr>{rows}</table>"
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
<h2 style="color:#12805c">Bullish (top {len(bull)})</h2>{table(bull, '#12805c')}
<h2 style="color:#c0392b">Bearish (top {len(bear)})</h2>{table(bear, '#c0392b')}
<h2 style="color:#12805c">Fresh bullish breakouts ({len(brk_up)})</h2>{brk_table(brk_up, '#12805c', 'BREAKOUT')}
<h2 style="color:#c0392b">Fresh bearish breakdowns ({len(brk_dn)})</h2>{brk_table(brk_dn, '#c0392b', 'BREAKDOWN')}
<div class="note">Breakout = close above the previous 20-day high; breakdown = close below the previous 20-day low.
Volume of 1.5x or more means more people took part, which makes the move more reliable.<br>Rule-based signals from trend, momentum, breakout and volume.
Not financial advice and not a guarantee. Always check the chart and use a stop-loss.</div>
</body></html>"""


# ----------------------------------------------------------------------------
# 5b. TELEGRAM ALERT (optional, used for the daily auto-run)
# ----------------------------------------------------------------------------
def send_telegram(bull, bear, total, data_date, html_path, brk_up, brk_dn):
    token = os.environ.get("TELEGRAM_TOKEN")
    chat = os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat:
        return
    import requests

    def lines(df):
        return "\n".join(f"{s}  {r['Score']:+d}  {r['Close']}  ({r['Change%']:+.1f}%)"
                         for s, r in df.head(10).iterrows()) or "none"

    def brk_lines(df):
        out = []
        for sym, r in df.head(10).iterrows():
            when = "today" if r["BrkAgo"] == 0 else f"{int(r['BrkAgo'])}d ago"
            hv = " HV" if r["BrkVol"] >= 1.5 else ""
            out.append(f"{sym}  {r['Close']}  broke {r['BrkLevel']} ({when}{hv})")
        return "\n".join(out) or "none"

    text = (f"Stock Scanner - data as of {data_date}\n{total} stocks scanned\n\n"
            f"BULLISH\n{lines(bull)}\n\nBEARISH\n{lines(bear)}\n\n"
            f"BULLISH BREAKOUTS\n{brk_lines(brk_up)}\n\nBEARISH BREAKDOWNS\n{brk_lines(brk_dn)}\n\n"
            "Rule-based signals, not advice. Check the chart first.")
    base = f"https://api.telegram.org/bot{token}"
    try:
        requests.post(f"{base}/sendMessage", data={"chat_id": chat, "text": text}, timeout=30)
        with open(html_path, "rb") as f:
            requests.post(f"{base}/sendDocument", data={"chat_id": chat},
                          files={"document": ("report.html", f)}, timeout=60)
        print("Telegram alert sent.")
    except Exception as e:
        print("Telegram failed:", e)


# ----------------------------------------------------------------------------
# 6. MAIN
# ----------------------------------------------------------------------------
def main():
    demo = "--demo" in sys.argv
    symbols = load_symbols()
    print(f"Scanning {len(symbols)} stocks{' (DEMO data)' if demo else ''} ...")
    prices = demo_prices(symbols) if demo else download_prices(symbols)
    if not prices:
        print("\nNo data downloaded. Check your internet connection and that yfinance is installed:")
        print("   python -m pip install --upgrade yfinance")
        return

    data_date = max(df.index[-1] for df in prices.values()).strftime("%d %b %Y")
    age_days = (pd.Timestamp.today().normalize() - max(df.index[-1] for df in prices.values()).normalize()).days
    if not demo and age_days > 4:
        print(f"Latest data is from {data_date} ({age_days} days old). Skipping, market data looks stale.")
        return

    rows = {}
    for sym, df in prices.items():
        res = score_stock(df)
        if res:
            rows[sym] = res
    results = pd.DataFrame.from_dict(rows, orient="index").sort_values("Score", ascending=False)
    results.index.name = "Stock"

    folder = os.path.dirname(os.path.abspath(__file__))
    results.to_csv(os.path.join(folder, "results.csv"))

    top = 20
    bull = results[results["Score"] >= 40].head(top)
    bear = results[results["Score"] <= -40].sort_values("Score").head(top)
    brk_up = results[results["Breakout"] == "UP"].sort_values(["BrkAgo", "BrkVol"], ascending=[True, False]).head(30)
    brk_dn = results[results["Breakout"] == "DOWN"].sort_values(["BrkAgo", "BrkVol"], ascending=[True, False]).head(30)
    stamp = f"Data as of {data_date} (run {datetime.now().strftime('%d %b %Y, %I:%M %p')})"
    html_path = os.path.join(folder, "report.html")
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(build_html(bull, bear, len(results), stamp, brk_up, brk_dn))

    cols = ["Score", "Close", "Change%", "RSI", "Why"]
    print(f"\n=== BULLISH ({len(bull)}) ===")
    print(bull[cols].to_string() if len(bull) else "none today")
    print(f"\n=== BEARISH ({len(bear)}) ===")
    print(bear[cols].to_string() if len(bear) else "none today")
    bcols = ["Close", "BrkLevel", "BrkAgo", "BrkVol"]
    print(f"\n=== FRESH BULLISH BREAKOUTS ({len(brk_up)}) ===")
    print(brk_up[bcols].to_string() if len(brk_up) else "none")
    print(f"\n=== FRESH BEARISH BREAKDOWNS ({len(brk_dn)}) ===")
    print(brk_dn[bcols].to_string() if len(brk_dn) else "none")
    print(f"\nScanned {len(results)} stocks. Saved results.csv and report.html in {folder}")
    if not demo:
        send_telegram(bull, bear, len(results), data_date, html_path, brk_up, brk_dn)
        if not os.environ.get("CI"):
            webbrowser.open("file://" + html_path)


if __name__ == "__main__":
    main()
