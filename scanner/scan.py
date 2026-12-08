"""Options wheel scanner - TEST VERSION.

Pulls delayed Yahoo data, applies Kelvin's TA checklist on the daily chart,
then prices monthly cash-secured puts, covered calls and weekly put spreads.
Writes one JSON file the dashboard page reads.  Research shortlist only.
"""
import csv, io, json, math, sys, time, urllib.request, datetime as dt
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np, pandas as pd, yfinance as yf
from scipy.stats import norm

R = 0.04                       # risk-free rate used in the probability maths
OUT = sys.argv[1] if len(sys.argv) > 1 else "scan.json"
SP500_CSV = "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv"

WATCHLIST = ["NVDA","GOOGL","COIN","PLTR","INTC","TSLA","MU","MRVL","SITM","NIO","NET","DDOG",
             "AMD","U","RIVN","AMZN","CRWD","CRWV","MRNA","SE","MARA","META","PAR","NFLX","MSTR",
             "XYZ","COST","ZM","AAPL","LLY","GME"]
EXTRA = ["SPY","QQQ","IWM"]                                  # index ETFs on top of the S&P 500
UNIVERSE = WATCHLIST + EXTRA


# ---------- indicators (Kelvin's settings) ----------
def ema(s, n): return s.ewm(span=n, adjust=False).mean()

def stoch_rsi(close, rsi_len=14, stoch_len=14, k=3, d=3):
    delta = close.diff()
    up = delta.clip(lower=0).ewm(alpha=1/rsi_len, adjust=False).mean()
    dn = (-delta.clip(upper=0)).ewm(alpha=1/rsi_len, adjust=False).mean()
    rsi = 100 - 100 / (1 + up / dn)
    lo, hi = rsi.rolling(stoch_len).min(), rsi.rolling(stoch_len).max()
    st = 100 * (rsi - lo) / (hi - lo)
    kk = st.rolling(k).mean(); dd = kk.rolling(d).mean()
    return kk, dd

def pivots(series, w=5, kind="low"):
    v = series.values; idx = []
    for i in range(w, len(v) - w):
        win = v[i - w:i + w + 1]
        if (kind == "low" and v[i] == win.min()) or (kind == "high" and v[i] == win.max()):
            idx.append(i)
    return idx

def ta_checklist(df):
    c, o, h, l = df["Close"], df["Open"], df["High"], df["Low"]
    e10, e21, e50, s200 = ema(c, 10), ema(c, 21), ema(c, 50), c.rolling(200).mean()
    macd = ema(c, 12) - ema(c, 26)
    k, d = stoch_rsi(c)
    price = float(c.iloc[-1])
    look = df.iloc[-140:]
    lows = [float(look["Low"].iloc[i]) for i in pivots(look["Low"], 5, "low")]
    highs = [float(look["High"].iloc[i]) for i in pivots(look["High"], 5, "high")]
    sup_c = [x for x in lows if x < price]
    res_c = [x for x in highs if x > price]
    support = max(sup_c) if sup_c else None
    resistance = min(res_c) if res_c else None
    touches = sum(1 for x in lows if support and abs(x - support) / support < 0.015)

    trend_up = bool(price > e10.iloc[-1] > 0 and e10.iloc[-1] > e21.iloc[-1] > e50.iloc[-1] > s200.iloc[-1])
    near_level = bool(support and (price - support) / price <= 0.04) or \
                 bool(e50.iloc[-1] <= price <= e21.iloc[-1] * 1.02)
    # bullish candle (engulfing or hammer) in the last 3 bars
    candle = None
    for i in range(-3, 0):
        po, pc, co, cc = o.iloc[i-1], c.iloc[i-1], o.iloc[i], c.iloc[i]
        body = abs(cc - co); rng = h.iloc[i] - l.iloc[i]
        if pc < po and cc > co and cc >= po and co <= pc:
            candle = "Bullish engulfing"
        elif rng > 0 and (min(co, cc) - l.iloc[i]) >= 2 * body and (h.iloc[i] - max(co, cc)) <= body:
            candle = "Hammer"
    # StochRSI crossover + dip: K crosses above D from the oversold zone in last 3 bars
    xdip = any(k.iloc[i-1] <= d.iloc[i-1] and k.iloc[i] > d.iloc[i] and min(k.iloc[i-1], d.iloc[i-1]) < 25
               for i in range(-3, 0))
    macd_up = bool(macd.iloc[-1] > 0)
    # potential double top: last two swing highs within 3% and price below them
    dbl_top = bool(len(highs) >= 2 and abs(highs[-1] - highs[-2]) / highs[-2] < 0.03 and price < min(highs[-2:]))
    bounce_low = float(l.iloc[-5:].min())
    off_bounce = (price - bounce_low) / bounce_low
    chase_ok = bool(off_bounce <= 0.02 or not near_level)

    checks = {"Trend stack up": trend_up, "At support / retracement": near_level,
              "Bullish candle": candle is not None, "StochRSI crossover + dip": bool(xdip),
              "MACD above zero": macd_up, "No double top": not dbl_top, "Not chasing (<2% off bounce)": chase_ok}
    rv = float(np.log(c).diff().iloc[-20:].std() * math.sqrt(252))
    return dict(price=round(price, 2), support=support and round(support, 2), resistance=resistance and round(resistance, 2),
                support_touches=touches, candle=candle, checks=checks, ta_score=sum(checks.values()),
                trend_up=trend_up, double_top=dbl_top, rv20=round(rv, 4),
                ema10=round(float(e10.iloc[-1]), 2), ema21=round(float(e21.iloc[-1]), 2),
                ema50=round(float(e50.iloc[-1]), 2), sma200=round(float(s200.iloc[-1]), 2),
                stoch_k=round(float(k.iloc[-1]), 1), macd=round(float(macd.iloc[-1]), 3))


# ---------- option maths ----------
def bs_put_stats(S, K, T, iv):
    if not (iv and iv > 0.01 and T > 0): return None
    d1 = (math.log(S / K) + (R + iv * iv / 2) * T) / (iv * math.sqrt(T)); d2 = d1 - iv * math.sqrt(T)
    return dict(delta=norm.cdf(d1) - 1, p_worthless=norm.cdf(d2))      # P(S_T > K), not delta

def bs_call_stats(S, K, T, iv):
    if not (iv and iv > 0.01 and T > 0): return None
    d1 = (math.log(S / K) + (R + iv * iv / 2) * T) / (iv * math.sqrt(T)); d2 = d1 - iv * math.sqrt(T)
    return dict(delta=norm.cdf(d1), p_worthless=norm.cdf(-d2))          # P(S_T < K)

def mid(row):
    b, a = row.get("bid", 0) or 0, row.get("ask", 0) or 0
    if b > 0 and a > 0: return (b + a) / 2, (a - b) / ((a + b) / 2), True
    lp = row.get("lastPrice", 0) or 0
    return lp, None, False

def clean(o):
    """Make data safe for browsers: NaN/Infinity (not valid JSON) become null, numpy types become plain numbers."""
    if isinstance(o, dict): return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [clean(v) for v in o]
    if isinstance(o, (bool, np.bool_)): return bool(o)
    if isinstance(o, (int, np.integer)): return int(o)
    if isinstance(o, (float, np.floating)): return float(o) if math.isfinite(o) else None
    if o is None or isinstance(o, str): return o
    return str(o)


def write_json(obj, path):
    with open(path, "w") as f:
        json.dump(clean(obj), f, separators=(",", ":"), allow_nan=False)


def pick_expiry(exps, today, lo, hi):
    out = []
    for e in exps:
        dte = (dt.date.fromisoformat(e) - today).days
        if lo <= dte <= hi: out.append((e, dte))
    return out


def sp500():
    raw = urllib.request.urlopen(SP500_CSV, timeout=30).read().decode()
    return [r["Symbol"].replace(".", "-") for r in csv.DictReader(io.StringIO(raw))]


def download(names, period):
    """Daily bars in chunks of 100 (one big request trips Yahoo)."""
    out = {}
    for i in range(0, len(names), 100):
        chunk = names[i:i + 100]
        h = yf.download(chunk, period=period, interval="1d", group_by="ticker", auto_adjust=False,
                        progress=False, threads=False)
        for t in chunk:
            try:
                d = h[t].dropna()
                if len(d): out[t] = d
            except Exception: pass
    return out


def scan_one(t, df, today):
    """One stock: TA + monthly cash-secured puts + this Friday's puts and put spreads.
    Rows carry only strike-level fields; the page joins stock-level fields (TA, support, watchlist) by ticker."""
    ta = ta_checklist(df)
    tk = yf.Ticker(t)
    earn = exdiv = None
    try:
        cal = tk.calendar or {}
        ed = cal.get("Earnings Date"); earn = str(ed[0]) if ed else None
        xd = cal.get("Ex-Dividend Date"); exdiv = str(xd) if xd else None
    except Exception: pass
    exps = list(tk.options or [])
    S = ta["price"]; ivs = []; monthly = []; weekly = []
    num = lambda x: 0 if x is None or pd.isna(x) else int(x)

    def puts(expiry, dte):
        ch = tk.option_chain(expiry); T = max(dte, 0.5) / 365; rows = []
        for _, r in ch.puts.iterrows():
            K = float(r["strike"]); iv = float(r.get("impliedVolatility") or 0)
            px, spr, live = mid(r)
            if px <= 0.04: continue
            st = bs_put_stats(S, K, T, iv)
            if not st: continue
            rows.append(dict(K=K, iv=iv, px=px, live=live, oi=num(r.get("openInterest")), **st))
        return rows

    earn_before = lambda exp: bool(earn and today.isoformat() <= earn[:10] <= exp)
    below_sup = lambda K: bool(ta["support"] and K <= ta["support"])

    # monthly cash-secured puts: 25-50 DTE, P(worthless) 0.65-0.92, strike below price
    for exp, dte in pick_expiry(exps, today, 25, 50)[:1]:
        rows = puts(exp, dte)
        m_iv = np.median([r["iv"] for r in rows if abs(r["K"] - S) / S < 0.05]) if rows else None
        em = round(S * m_iv * math.sqrt(dte / 365), 2) if m_iv else None
        ivs += [r["iv"] for r in rows]
        for r in rows:
            if r["K"] < S and 0.65 <= r["p_worthless"] <= 0.92 and r["oi"] >= 50:
                monthly.append(dict(ticker=t, expiry=exp, dte=dte, strike=r["K"], premium=round(r["px"], 2),
                    credit=round(r["px"] * 100), capital=round(r["K"] * 100),
                    ret=round(r["px"] / r["K"], 4), ann=round(r["px"] / r["K"] * 365 / dte, 4),
                    cushion=round((S - r["K"]) / S, 4), exp_move=em, delta=round(r["delta"], 3),
                    p_worthless=round(r["p_worthless"], 3), iv=round(r["iv"], 3), live_quote=r["live"],
                    below_support=below_sup(r["K"]), earnings_before=earn_before(exp)))

    # weekly: this Friday (1-7 DTE). Only strikes below the expected move to Friday are kept.
    fridays = [e for e in exps if dt.date.fromisoformat(e).weekday() == 4]
    for exp, dte in pick_expiry(fridays, today, 1, 7)[:1]:
        rows = sorted(puts(exp, dte), key=lambda r: r["K"])
        ivs += [r["iv"] for r in rows]
        atm_iv = np.median([r["iv"] for r in rows if abs(r["K"] - S) / S < 0.05]) if rows else None
        em = S * atm_iv * math.sqrt(max(dte, 0.5) / 365) if atm_iv else None
        if not em: continue
        for i, r in enumerate(rows):
            if not (r["K"] <= S - em and r["p_worthless"] >= 0.70 and r["oi"] >= 100): continue
            base = dict(ticker=t, expiry=exp, dte=dte, strike=r["K"], p_worthless=round(r["p_worthless"], 3),
                        delta=round(r["delta"], 3), iv=round(r["iv"], 3), exp_move=round(em, 2),
                        below_support=below_sup(r["K"]), earnings_before=earn_before(exp), live_quote=r["live"])
            weekly.append(dict(base, kind="csp", premium=round(r["px"], 2), credit=round(r["px"] * 100),
                               capital=round(r["K"] * 100), ret=round(r["px"] / r["K"], 4),
                               cushion=round((S - r["K"]) / S, 4)))
            for lo in rows[max(0, i - 3):i]:                 # long leg 1-3 strikes lower
                width = r["K"] - lo["K"]; cr = r["px"] - lo["px"]
                if width <= 0 or cr <= 0.03: continue
                weekly.append(dict(base, kind="spread", long_strike=lo["K"], width=width,
                                   credit=round(cr * 100), premium=round(cr, 2), max_loss=round((width - cr) * 100),
                                   breakeven_win=round((width - cr) / width, 3),
                                   ret_on_risk=round(cr / (width - cr), 3)))
    stock = dict(ticker=t, watchlist=t in WATCHLIST, earnings=earn and earn[:10], ex_div=exdiv and exdiv[:10],
                 atm_iv=round(float(np.median(ivs)), 3) if ivs else None, **ta)
    return stock, monthly, weekly


def main():
    today = dt.date.today()
    names = sorted(set(sp500()) | set(UNIVERSE))
    print(f"{len(names)} tickers", file=sys.stderr)
    hist = download(names + ["^VIX", "^VIX3M"], "2y")
    vix = float(hist["^VIX"]["Close"].iloc[-1]); vix3m = float(hist["^VIX3M"]["Close"].iloc[-1])
    vix_hist = hist["^VIX"]["Close"].iloc[-252:]
    spy_ta = ta_checklist(hist["SPY"])
    weather = dict(vix=round(vix, 2), vix3m=round(vix3m, 2),
                   vix_pct_1y=round(float((vix_hist < vix).mean() * 100)), spy_trend_up=spy_ta["trend_up"], spy_price=spy_ta["price"])

    stocks, monthly, weekly, failed = [], [], [], []
    todo = [t for t in names if t in hist and len(hist[t]) >= 210]

    def collect(res):
        s, m, w = res; stocks.append(s); monthly.extend(m); weekly.extend(w)

    with ThreadPoolExecutor(6) as pool:
        futs = {pool.submit(scan_one, t, hist[t], today): t for t in todo}
        for f in as_completed(futs):
            try: collect(f.result())
            except Exception: failed.append(futs[f])
    for t in failed:                                   # one slow retry for anything that tripped
        try: time.sleep(0.5); collect(scan_one(t, hist[t], today))
        except Exception as e: print("skip", t, repr(e)[:120], file=sys.stderr)
    stocks.sort(key=lambda s: s["ticker"])

    out = dict(generated=dt.datetime.now(dt.timezone.utc).isoformat(timespec="minutes"),
               data_note="Yahoo Finance, ~15 min delayed; weekend runs use Friday's closing quotes",
               weather=weather, stocks=stocks, monthly=monthly, weekly=weekly)
    # Guard: a run while Yahoo's option quotes are blank (e.g. a delayed run in the US overnight)
    # returns far fewer contracts. Keep the previous, fuller scan instead of replacing it.
    try:
        prev = json.load(open(OUT))
        if len(prev.get("monthly", [])) >= 300 and len(monthly) < 0.4 * len(prev["monthly"]):
            print(f"thin scan ({len(monthly)} vs {len(prev['monthly'])} monthly rows) - keeping the previous file", file=sys.stderr)
            return
    except Exception: pass
    write_json(out, OUT)
    print(f"stocks={len(stocks)} monthly={len(monthly)} weekly={len(weekly)} retried={len(failed)}", file=sys.stderr)


if __name__ == "__main__":
    main()
