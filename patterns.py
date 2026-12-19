"""
Chart pattern and candlestick recognition (rule-based, on daily candles).

Bullish patterns are written once.  Bearish patterns are found by running the same
code on a mirrored (upside-down) chart, then turning the answers back.

Each pattern comes with its usual "outcome":
   target = measured move (the pattern's height projected from the breakout level)
   stop   = the level where the pattern is invalidated

Status:  breakout = price just broke the key level (last ~3 days)
         forming  = pattern is in place and price is near the trigger level
         candle   = a candlestick reversal signal on the latest candle(s)

These are RULES OF THUMB found by code. Real chart reading has more judgement,
so always look at the chart yourself.
"""

import numpy as np

K = 4  # a swing point needs 4 lower/higher candles on each side


def _pivots(h, l, k=K):
    hi, lo = [], []
    for i in range(k, len(h) - k):
        if h[i] > h[i - k:i].max() and h[i] >= h[i + 1:i + k + 1].max():
            hi.append(i)
        if l[i] < l[i - k:i].min() and l[i] <= l[i + 1:i + k + 1].min():
            lo.append(i)
    return hi, lo


def _bull(o, h, l, c, s):
    """Bullish patterns on the given arrays. s = a positive price scale (the real price)."""
    n = len(c)
    out = []
    hi, lo = _pivots(h, l)

    # ---------- Double bottom ----------
    if len(lo) >= 2:
        i1, i2 = lo[-2], lo[-1]
        a, b = l[i1], l[i2]
        prior_fall = h[max(0, i1 - 30):i1].max() - a if i1 > 0 else 0   # must follow a real decline
        if 10 <= i2 - i1 <= 60 and abs(a - b) / s <= 0.02 and i2 >= n - 45 and prior_fall / s >= 0.08:
            neck, bottom = h[i1:i2 + 1].max(), min(a, b)
            depth = neck - bottom
            if depth / s >= 0.07 and l[i2:].min() >= bottom - 0.005 * s:
                above = np.where(c[i2 + 1:] > neck)[0]
                if len(above) == 0:
                    if c[-1] >= neck - 0.015 * s:
                        out.append(("Double bottom", "forming", neck + depth, bottom))
                elif i2 + 1 + above[0] >= n - 3:
                    out.append(("Double bottom", "breakout", neck + depth, bottom))

    # ---------- Inverse head and shoulders ----------
    if len(lo) >= 3:
        p1, p2, p3 = lo[-3:]
        if (l[p2] < min(l[p1], l[p3]) - 0.03 * s and abs(l[p1] - l[p3]) / s <= 0.06
                and p2 - p1 >= 4 and p3 - p2 >= 4 and p3 - p1 <= 80 and p3 >= n - 45):
            t1, t2 = h[p1:p2 + 1].max(), h[p2:p3 + 1].max()
            neck = (t1 + t2) / 2
            height = neck - l[p2]
            if abs(t1 - t2) / s <= 0.05 and height / s >= 0.04 and l[p3:].min() >= l[p2]:
                above = np.where(c[p3 + 1:] > neck)[0]
                if len(above) == 0:
                    if c[-1] >= neck - 0.03 * s:
                        out.append(("Inverse head and shoulders", "forming", neck + height, l[p3]))
                elif p3 + 1 + above[0] >= n - 3:
                    out.append(("Inverse head and shoulders", "breakout", neck + height, l[p3]))

    # ---------- Ascending / symmetrical triangle (upside break) ----------
    hr = [i for i in hi if i >= n - 70][-3:]
    lr = [i for i in lo if i >= n - 70][-3:]
    if len(hr) >= 2 and len(lr) >= 2 and hr[-1] - hr[0] >= 10 and lr[-1] - lr[0] >= 10:
        ph = np.polyfit(hr, h[hr], 1)
        pl = np.polyfit(lr, l[lr], 1)
        res_now, sup_now = np.polyval(ph, n - 1), np.polyval(pl, n - 1)
        x0 = min(hr[0], lr[0])
        height = np.polyval(ph, x0) - np.polyval(pl, x0)
        sh, sl = ph[0] / s * 100, pl[0] / s * 100      # % per bar
        if res_now > sup_now and height / s >= 0.03 and (res_now - sup_now) / s >= 0.01:
            name = None
            if abs(sh) <= 0.05 and sl > 0.05:
                name = "Ascending triangle"
            elif sh < -0.05 and sl > 0.05:
                name = "Symmetrical triangle (upside)"
            if name:
                stop = (res_now + sup_now) / 2
                inside_before = n >= 5 and c[-4] <= np.polyval(ph, n - 4) + 0.002 * s
                if c[-1] > res_now + 0.002 * s and inside_before:
                    out.append((name, "breakout", res_now + height, stop))
                elif name == "Ascending triangle" and res_now - 0.02 * s <= c[-1] <= res_now + 0.002 * s:
                    out.append((name, "forming", res_now + height, stop))

    # ---------- Bull flag ----------
    for L in range(5, 16):
        ps = n - 1 - L - 15
        if ps < 0:
            break
        pole_h, pole_l = h[ps:n - 1 - L], l[ps:n - 1 - L]
        ib, ia = int(np.argmax(pole_h)), int(np.argmin(pole_l))
        if ib < 10 or ia >= ib:
            continue
        top, base = pole_h.max(), pole_l.min()
        if (top - base) / s < 0.12:
            continue
        fh, fl = h[n - 1 - L:n - 1].max(), l[n - 1 - L:n - 1].min()
        if fh > top + 0.02 * s or (top - fl) / (top - base) > 0.5 or (fh - fl) / s > 0.10:
            continue
        if c[-1] > fh + 0.002 * s:
            out.append(("Bull flag", "breakout", fh + (top - base), fl))
            break
        if c[-1] >= fh - 0.015 * s:
            out.append(("Bull flag", "forming", fh + (top - base), fl))
            break

    # ---------- Candlestick reversals (after a fall) ----------
    if n >= 8:
        body = np.abs(c - o)
        rng = h - l
        down1 = c[-2] < c[-6] - 0.02 * s
        down2 = c[-3] < c[-7] - 0.02 * s

        def candle(name, stop):
            stop = stop - 0.002 * s
            risk = c[-1] - stop
            if 0.005 * s <= risk <= 0.08 * s:
                out.append((name, "candle", c[-1] + 2 * risk, stop))

        if (down1 and c[-2] < o[-2] and c[-1] > o[-1] and o[-1] <= c[-2]
                and c[-1] >= o[-2] and body[-1] > body[-2]):
            candle("Bullish engulfing", min(l[-1], l[-2]))
        if (down1 and rng[-1] > 0 and body[-1] <= 0.35 * rng[-1]
                and (min(o[-1], c[-1]) - l[-1]) >= 2 * body[-1]
                and (h[-1] - max(o[-1], c[-1])) <= 0.25 * rng[-1]):
            candle("Hammer", l[-1])
        if (down2 and c[-3] < o[-3] and body[-2] <= 0.35 * body[-3] and c[-1] > o[-1]
                and c[-1] > (o[-3] + c[-3]) / 2):
            candle("Morning star", min(l[-1], l[-2], l[-3]))
    return out


_MIRROR_NAMES = {
    "Double bottom": "Double top",
    "Inverse head and shoulders": "Head and shoulders",
    "Ascending triangle": "Descending triangle",
    "Symmetrical triangle (upside)": "Symmetrical triangle (downside)",
    "Bull flag": "Bear flag",
    "Bullish engulfing": "Bearish engulfing",
    "Hammer": "Shooting star",
    "Morning star": "Evening star",
}
_RANK = {"breakout": 3, "forming": 2, "candle": 1}


def detect_all(df, lookback=120):
    """Every pattern found on the latest candles: list of dicts."""
    d = df.iloc[-lookback:]
    if len(d) < 40:
        return []
    o, h, l, c = (d[x].values.astype(float) for x in ("Open", "High", "Low", "Close"))
    if np.isnan(c).any() or np.isnan(h).any() or np.isnan(l).any() or np.isnan(o).any():
        return []
    s = float(c[-1])
    found = []
    for name, status, target, stop in _bull(o, h, l, c, s):
        found.append({"name": name, "bias": "BULL", "status": status, "target": float(target), "stop": float(stop)})
    # mirrored chart -> bearish patterns
    for name, status, target, stop in _bull(-o, -l, -h, -c, s):
        found.append({"name": _MIRROR_NAMES[name], "bias": "BEAR", "status": status,
                      "target": float(-target), "stop": float(-stop)})
    found.sort(key=lambda p: -_RANK[p["status"]])
    return found


def best_pattern(df):
    try:
        f = detect_all(df)
    except Exception:
        return None
    return f[0] if f else None
