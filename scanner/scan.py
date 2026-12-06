"""Options wheel scanner - TEST VERSION.

Pulls delayed Yahoo data, applies Kelvin's TA checklist on the daily chart,
then prices monthly cash-secured puts, covered calls and weekly put spreads.
Writes one JSON file the dashboard page reads.  Research shortlist only.
"""
import json, math, sys, datetime as dt
import numpy as np, pandas as pd, yfinance as yf
from scipy.stats import norm

R = 0.04                       # risk-free rate used in the probability maths
OUT = sys.argv[1] if len(sys.argv) > 1 else "scan.json"

WATCHLIST = ["NVDA","GOOGL","COIN","PLTR","INTC","TSLA","MU","MRVL","SITM","NIO","NET","DDOG",
             "AMD","U","RIVN","AMZN","CRWD","CRWV","MRNA","SE","MARA","META","PAR","NFLX","MSTR",
             "XYZ","COST","ZM","AAPL","LLY","GME"]
EXTRA = ["MSFT","JPM","V","KO","WMT","SPY","QQQ","IWM"]      # test-only additions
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

def pick_expiry(exps, today, lo, hi):
    out = []
    for e in exps:
        dte = (dt.date.fromisoformat(e) - today).days
        if lo <= dte <= hi: out.append((e, dte))
    return out


def main():
    today = dt.date.today()
    hist = yf.download(UNIVERSE + ["^VIX", "^VIX3M"], period="2y", interval="1d",
                       group_by="ticker", auto_adjust=False, progress=False, threads=False)
    vix = float(hist["^VIX"]["Close"].dropna().iloc[-1]); vix3m = float(hist["^VIX3M"]["Close"].dropna().iloc[-1])
    vix_hist = hist["^VIX"]["Close"].dropna().iloc[-252:]
    spy_ta = ta_checklist(hist["SPY"].dropna())
    weather = dict(vix=round(vix, 2), vix3m=round(vix3m, 2), vix_term="Calm (contango)" if vix < vix3m else "Stressed (backwardation)",
                   vix_pct_1y=round(float((vix_hist < vix).mean() * 100)), spy_trend_up=spy_ta["trend_up"], spy_price=spy_ta["price"])

    stocks, monthly, calls, weekly = [], [], [], []
    for t in UNIVERSE:
        try:
            df = hist[t].dropna()
            if len(df) < 210: continue
            ta = ta_checklist(df)
            tk = yf.Ticker(t)
            earn = exdiv = None
            try:
                cal = tk.calendar or {}
                ed = cal.get("Earnings Date"); earn = str(ed[0]) if ed else None
                xd = cal.get("Ex-Dividend Date"); exdiv = str(xd) if xd else None
            except Exception: pass
            exps = list(tk.options or [])
            stock = dict(ticker=t, watchlist=t in WATCHLIST, earnings=earn, ex_div=exdiv, **ta)
            S = ta["price"]; ivs = []

            def scan(expiry, dte, kind):
                ch = tk.option_chain(expiry)
                T = max(dte, 0.5) / 365
                tbl = ch.puts if kind != "call" else ch.calls
                rows = []
                for _, r in tbl.iterrows():
                    K = float(r["strike"]); iv = float(r.get("impliedVolatility") or 0)
                    px, spr, live = mid(r)
                    if px <= 0.04: continue
                    st = (bs_call_stats if kind == "call" else bs_put_stats)(S, K, T, iv)
                    if not st: continue
                    num = lambda x: 0 if x is None or pd.isna(x) else int(x)
                    rows.append(dict(K=K, iv=iv, px=px, spr=spr, live=live, oi=num(r.get("openInterest")),
                                     vol=num(r.get("volume")), **st))
                return rows

            earn_before = lambda exp: bool(earn and today.isoformat() <= earn[:10] <= exp)

            # monthly cash-secured puts: 25-50 DTE, P(worthless) 0.65-0.92, strike below price
            for exp, dte in pick_expiry(exps, today, 25, 50)[:1]:
                prows = scan(exp, dte, "put")
                m_iv = np.median([r["iv"] for r in prows if abs(r["K"] - S) / S < 0.05]) if prows else None
                m_em = round(S * m_iv * math.sqrt(dte / 365), 2) if m_iv else None
                for r in prows:
                    ivs.append(r["iv"])
                    if r["K"] < S and 0.65 <= r["p_worthless"] <= 0.92 and r["oi"] >= 50:
                        cap = r["K"] * 100
                        monthly.append(dict(ticker=t, watchlist=t in WATCHLIST, expiry=exp, dte=dte, strike=r["K"], price=S,
                            premium=round(r["px"], 2), credit=round(r["px"] * 100), capital=round(cap),
                            ret=round(r["px"] / r["K"], 4), ann=round(r["px"] / r["K"] * 365 / dte, 4),
                            cushion=round((S - r["K"]) / S, 4), breakeven=round(r["K"] - r["px"], 2), exp_move=m_em,
                            delta=round(r["delta"], 3), p_worthless=round(r["p_worthless"], 3), iv=round(r["iv"], 3),
                            iv_vs_rv=round(r["iv"] / ta["rv20"], 2) if ta["rv20"] else None,
                            spread_pct=r["spr"] and round(r["spr"], 3), live_quote=r["live"], oi=r["oi"],
                            below_support=bool(ta["support"] and r["K"] <= ta["support"]),
                            earnings_before=earn_before(exp), ta_score=ta["ta_score"], trend_up=ta["trend_up"],
                            double_top=ta["double_top"], support=ta["support"]))
                # covered calls for every scanned stock; the page filters by the ticker + cost he types in
                if True:
                    for r in scan(exp, dte, "call"):
                        if r["K"] > S and r["p_worthless"] >= 0.60 and r["oi"] >= 10:
                            calls.append(dict(ticker=t, expiry=exp, dte=dte, strike=r["K"], price=S, exp_move=m_em,
                                premium=round(r["px"], 2), credit=round(r["px"] * 100), ret=round(r["px"] / S, 4),
                                ann=round(r["px"] / S * 365 / dte, 4),
                                at_resistance=bool(ta["resistance"] and r["K"] >= ta["resistance"]),
                                delta=round(r["delta"], 3), p_worthless=round(r["p_worthless"], 3), iv=round(r["iv"], 3),
                                oi=r["oi"], spread_pct=r["spr"] and round(r["spr"], 3), live_quote=r["live"],
                                ex_div=exdiv, earnings_before=earn_before(exp), resistance=ta["resistance"]))

            # weekly: nearest expiry 1-7 DTE -> cash-secured put rows + put credit spreads
            fridays = [e for e in exps if dt.date.fromisoformat(e).weekday() == 4]
            for exp, dte in pick_expiry(fridays, today, 1, 7)[:1]:
                rows = sorted(scan(exp, dte, "put"), key=lambda r: r["K"])
                ivs += [r["iv"] for r in rows]
                atm_iv = np.median([r["iv"] for r in rows if abs(r["K"] - S) / S < 0.05]) if rows else None
                em = S * atm_iv * math.sqrt(max(dte, 0.5) / 365) if atm_iv else None
                for i, r in enumerate(rows):
                    if not (r["K"] < S and r["p_worthless"] >= 0.70 and r["oi"] >= 100): continue
                    below_em = bool(em and r["K"] <= S - em)
                    base = dict(ticker=t, watchlist=t in WATCHLIST, expiry=exp, dte=dte, strike=r["K"], price=S,
                                p_worthless=round(r["p_worthless"], 3), delta=round(r["delta"], 3), iv=round(r["iv"], 3),
                                exp_move=em and round(em, 2), below_exp_move=below_em,
                                below_support=bool(ta["support"] and r["K"] <= ta["support"]),
                                earnings_before=earn_before(exp), ta_score=ta["ta_score"], trend_up=ta["trend_up"],
                                double_top=ta["double_top"], live_quote=r["live"], oi=r["oi"],
                                spread_pct=r["spr"] and round(r["spr"], 3))
                    weekly.append(dict(base, kind="csp", premium=round(r["px"], 2), credit=round(r["px"] * 100),
                                       capital=round(r["K"] * 100), ret=round(r["px"] / r["K"], 4),
                                       cushion=round((S - r["K"]) / S, 4)))
                    for lo in rows[max(0, i - 5):i]:                 # long leg 1-5 strikes lower
                        width = r["K"] - lo["K"]; cr = r["px"] - lo["px"]
                        if width <= 0 or cr <= 0.03: continue
                        weekly.append(dict(base, kind="spread", long_strike=lo["K"], width=width,
                                           credit=round(cr * 100), premium=round(cr, 2), max_loss=round((width - cr) * 100),
                                           breakeven_win=round((width - cr) / width, 3),
                                           ret_on_risk=round(cr / (width - cr), 3)))
            stock["atm_iv"] = round(float(np.median(ivs)), 3) if ivs else None
            stocks.append(stock)
            print("ok", t, file=sys.stderr)
        except Exception as e:
            print("skip", t, repr(e)[:120], file=sys.stderr)

    out = dict(generated=dt.datetime.now(dt.timezone.utc).isoformat(timespec="minutes"), data_note="Yahoo Finance, ~15 min delayed; weekend runs use Friday's closing quotes",
               weather=weather, stocks=stocks, monthly=monthly, calls=calls, weekly=weekly)
    json.dump(out, open(OUT, "w"), default=lambda o: None if (isinstance(o, float) and math.isnan(o)) else str(o))
    print(f"stocks={len(stocks)} monthly={len(monthly)} calls={len(calls)} weekly={len(weekly)}", file=sys.stderr)

if __name__ == "__main__":
    main()
