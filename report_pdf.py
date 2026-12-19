"""
PDF version of the daily report (opens on any phone or laptop).
Uses only the standard PDF fonts, so no font files are needed.
"""

from xml.sax.saxutils import escape

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

GREEN = colors.HexColor("#12805c")
RED = colors.HexColor("#c0392b")
AMBER = colors.HexColor("#8a6d00")
GREY = colors.HexColor("#eef0f3")

_ss = getSampleStyleSheet()
H1 = ParagraphStyle("h1", parent=_ss["Heading1"], fontSize=18, spaceAfter=2)
H2 = ParagraphStyle("h2", parent=_ss["Heading2"], fontSize=12, spaceBefore=10, spaceAfter=4, keepWithNext=1)
BODY = ParagraphStyle("body", parent=_ss["BodyText"], fontSize=9, leading=12)
SMALL = ParagraphStyle("small", parent=_ss["BodyText"], fontSize=7.5, leading=10, textColor=colors.HexColor("#666666"))
CELL = ParagraphStyle("cell", parent=_ss["BodyText"], fontSize=7.5, leading=9.5)
CELLB = ParagraphStyle("cellb", parent=CELL, fontName="Helvetica-Bold")


def _p(text, style=CELL):
    return Paragraph(escape(str(text)), style)


def _table(header, rows, widths, colour):
    data = [[_p(h, CELLB) for h in header]] + [[c if not isinstance(c, str) else _p(c) for c in r] for r in rows]
    t = Table(data, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), GREY),
        ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#d5d9df")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TEXTCOLOR", (1, 1), (1, -1), colour),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#fafbfc")]),
        ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    return t


def _section(story, title, table_or_text, colour=None):
    style = ParagraphStyle("h2c", parent=H2, textColor=colour) if colour else H2
    story.append(Paragraph(escape(title), style))
    if isinstance(table_or_text, str):
        story.append(Paragraph(escape(table_or_text), BODY))
    else:
        story.append(table_or_text)


def build_pdf(path, stamp, total, mkt, fo, pats, bull, bear, brk_up, brk_dn, news_up, news_dn, news_ok):
    doc = SimpleDocTemplate(path, pagesize=landscape(A4), leftMargin=12 * mm, rightMargin=12 * mm,
                            topMargin=10 * mm, bottomMargin=10 * mm, title="Stock Scanner Report")
    W = landscape(A4)[0] - 24 * mm
    story = [Paragraph("Stock Scanner - F&amp;O daily report", H1),
             Paragraph(escape(f"{stamp}  |  {total} stocks scanned  |  daily charts"), SMALL)]

    # ---- market ----
    if mkt:
        col = {"BULLISH": GREEN, "BEARISH": RED}.get(mkt["label"], AMBER)
        story.append(Paragraph(escape(f"Market trend: {mkt['label']}"), ParagraphStyle("m", parent=H2, textColor=col)))
        story.append(Paragraph(escape(mkt["detail"]), BODY))
        story.append(Paragraph(escape(
            f"{mkt['breadth']}% of F&O stocks are above their 50-day average. "
            f"{mkt['n_bull']} bullish and {mkt['n_bear']} bearish signals today."), BODY))
        story.append(Paragraph(escape("Strongest sectors: " + ", ".join(f"{k} ({sc:+d})" for k, sc, _ in mkt["strong"])), BODY))
        story.append(Paragraph(escape("Weakest sectors: " + ", ".join(f"{k} ({sc:+d})" for k, sc, _ in mkt["weak"])), BODY))

    # ---- F&O ideas ----
    if fo is not None and len(fo):
        rows = [[s, r["Idea"], r["Close"], f"{r['StopLoss']} ({r['ToSL%']}%)", f"{r['Target']} ({r['ToTarget%']}%)", r["Why"]]
                for s, r in fo.iterrows()]
        rows = [[_p(c, CELLB) if i == 0 else c for i, c in enumerate(map(str, r))] for r in rows]
        _section(story, "Top F&O ideas (starting points, not rules)",
                 _table(["Stock", "Idea", "Price", "Stop-loss", "Target", "Why"], rows,
                        [W * x for x in (.09, .17, .08, .14, .14, .38)], colors.black))
        story.append(Paragraph("Stop-loss and target apply to the stock's price (1.5 x and 3 x its average daily range). "
                               "If you trade options, exit when the stock reaches those levels.", SMALL))
    else:
        _section(story, "Top F&O ideas", "None today: no stock had a strong enough combination of signals.")

    # ---- chart patterns ----
    if pats is not None and len(pats):
        rows = []
        for s, r in pats.iterrows():
            side = "bullish" if r["PatBias"] == "BULL" else "bearish"
            rows.append([s, f"{r['Pattern']} ({side})", r["PatStatus"], r["Close"], r["PatTarget"], r["PatStop"]])
        _section(story, "Chart patterns spotted",
                 _table(["Stock", "Pattern", "Status", "Price", "Usual target", "Fails if price goes past"],
                        [[str(x) for x in r] for r in rows], [W * x for x in (.1, .3, .1, .1, .14, .26)], colors.black))
        story.append(Paragraph("breakout = key level just broken (last 3 days); forming = pattern in place, price near the "
                               "trigger; candle = candlestick reversal on the latest candle. Target = the pattern's usual "
                               "measured move, not a promise.", SMALL))

    # ---- bullish / bearish ----
    def score_rows(df):
        return [[s, f"{int(r['Score']):+d}", r["Close"], f"{r['Change%']}%", r["RSI"], f"{r['VolRatio']}x",
                 r["StopLoss"], r["Target"], r["Why"]] for s, r in df.iterrows()]

    hdr = ["Stock", "Score", "Close", "Day", "RSI", "Volume", "Stop-loss", "Target", "Why"]
    wid = [W * x for x in (.09, .06, .07, .06, .05, .06, .08, .08, .45)]
    for title, df, col in (("Bullish (top 20)", bull, GREEN), ("Bearish (top 20)", bear, RED)):
        if len(df):
            _section(story, title, _table(hdr, [[str(x) for x in r] for r in score_rows(df)], wid, col), col)
        else:
            _section(story, title, "None today.", col)

    # ---- breakouts ----
    def brk_rows(df):
        out = []
        for s, r in df.head(20).iterrows():
            when = "Today" if r["BrkAgo"] == 0 else f"{int(r['BrkAgo'])} day(s) ago"
            vol = f"{r['BrkVol']}x" + (" (high volume)" if r["BrkVol"] >= 1.5 else "")
            out.append([s, when, r["BrkLevel"], r["Close"], vol, f"{int(r['Score']):+d}"])
        return out

    bh = ["Stock", "When", "Level broken", "Close", "Volume", "Score"]
    bw = [W * x for x in (.12, .16, .16, .14, .26, .16)]
    for title, df, col in (("Fresh bullish breakouts (above 20-day high)", brk_up, GREEN),
                           ("Fresh bearish breakdowns (below 20-day low)", brk_dn, RED)):
        if df is not None and len(df):
            _section(story, title, _table(bh, [[str(x) for x in r] for r in brk_rows(df)], bw, col), col)
        else:
            _section(story, title, "None in the last 3 sessions.", col)

    # ---- news ----
    if news_ok:
        nh = ["Stock", "News", "Chart", "Close", "Stories", "Top headline"]
        nw = [W * x for x in (.09, .06, .06, .08, .07, .64)]
        for title, df, col in (("News and chart agree: positive", news_up, GREEN), ("News and chart agree: negative", news_dn, RED)):
            if df is not None and len(df):
                rows = [[s, f"{int(r['NewsScore']):+d}", f"{int(r['Score']):+d}", r["Close"], int(r["NewsCount"]), r["Headline"]]
                        for s, r in df.iterrows()]
                _section(story, title, _table(nh, [[str(x) for x in r] for r in rows], nw, col), col)
            else:
                _section(story, title, "No stock has both matching news and a matching chart today.", col)
        story.append(Paragraph("News score is a rough keyword reading of recent headlines. Read the real story before acting.", SMALL))
    else:
        _section(story, "News", "News feeds could not be reached this run.")

    story += [Spacer(1, 6), Paragraph(
        "Rule-based signals from trend, momentum, breakouts, patterns, volume and news. Not financial advice and not a "
        "guarantee. F&amp;O is risky: use a stop-loss and size positions small.", SMALL)]
    doc.build(story)
