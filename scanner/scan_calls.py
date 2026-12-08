"""Covered-call scan across the S&P 500 (plus the main scan's universe).

For each stock: one monthly expiry (25-50 days), every call strike above today's
price with a usable premium. Written compactly to calls.json; the dashboard's
Covered calls tab loads it only when opened and filters by the ticker + cost typed in.
Research shortlist only.
"""
import csv, io, json, math, sys, time, urllib.request, datetime as dt
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np, yfinance as yf
from scan import ta_checklist, bs_call_stats, mid, pick_expiry, write_json, UNIVERSE

OUT = sys.argv[1] if len(sys.argv) > 1 else "calls.json"
SP500_CSV = "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv"
ETFS = {"SPY", "QQQ", "IWM"}


def sp500():
    raw = urllib.request.urlopen(SP500_CSV, timeout=30).read().decode()
    return [r["Symbol"].replace(".", "-") for r in csv.DictReader(io.StringIO(raw))]


def one(t, df, today):
    tk = yf.Ticker(t)
    exps = list(tk.options or [])
    pick = pick_expiry(exps, today, 25, 50)[:1]
    if not pick: return None
    exp, dte = pick[0]
    ta = ta_checklist(df) if len(df) >= 150 else None
    S = float(df["Close"].iloc[-1])
    ch = tk.option_chain(exp); T = dte / 365
    atm = [float(r["impliedVolatility"]) for _, r in ch.calls.iterrows() if abs(float(r["strike"]) - S) / S < 0.05 and r["impliedVolatility"]]
    em = round(S * float(np.median(atm)) * math.sqrt(T), 2) if atm else None
    earn = exdiv = None
    try:
        cal = tk.calendar or {}
        ed = cal.get("Earnings Date"); earn = str(ed[0]) if ed else None
        xd = cal.get("Ex-Dividend Date"); exdiv = str(xd) if xd else None
    except Exception: pass
    rows = []
    for _, r in ch.calls.iterrows():
        K = float(r["strike"]); iv = float(r.get("impliedVolatility") or 0)
        if K <= S: continue
        px, spr, live = mid(r)
        if px <= 0.04: continue
        st = bs_call_stats(S, K, T, iv)
        if not st or st["p_worthless"] < 0.5: continue
        oi = r.get("openInterest"); oi = 0 if oi is None or oi != oi else int(oi)
        if oi < 10: continue
        # [strike, premium, chance kept, delta, iv, open interest, live quote, bid/ask spread %]
        rows.append([K, round(px, 2), round(st["p_worthless"], 3), round(st["delta"], 3), round(iv, 3), oi,
                     1 if live else 0, spr and round(spr, 3)])
    if not rows: return None
    return dict(t=t, price=round(S, 2), expiry=exp, dte=dte, em=em,
                resistance=ta and ta["resistance"], ex_div=exdiv and exdiv[:10],
                earnings_before=bool(earn and today.isoformat() <= earn[:10] <= exp), rows=rows)


def main():
    today = dt.date.today()
    names = sorted(set(sp500()) | (set(UNIVERSE) - ETFS))
    print(f"{len(names)} tickers", file=sys.stderr)
    hist = {}
    for i in range(0, len(names), 100):
        chunk = names[i:i + 100]
        h = yf.download(chunk, period="1y", interval="1d", group_by="ticker", auto_adjust=False, progress=False, threads=False)
        for t in chunk:
            try:
                d = h[t].dropna()
                if len(d): hist[t] = d
            except Exception: pass
    print(f"price history for {len(hist)}", file=sys.stderr)

    out, failed = [], []
    with ThreadPoolExecutor(6) as pool:
        futs = {pool.submit(one, t, hist[t], today): t for t in hist}
        for f in as_completed(futs):
            try:
                r = f.result()
                if r: out.append(r)
            except Exception: failed.append(futs[f])
    for t in failed:                                   # one slow retry for anything that tripped
        try:
            time.sleep(0.5); r = one(t, hist[t], today)
            if r: out.append(r)
        except Exception as e:
            print("skip", t, repr(e)[:100], file=sys.stderr)
    out.sort(key=lambda x: x["t"])
    # Guard: a run while option quotes are blank (US overnight) returns far fewer stocks. Keep the fuller file.
    try:
        prev = json.load(open(OUT))
        if len(prev.get("stocks", [])) >= 200 and len(out) < 0.6 * len(prev["stocks"]):
            print(f"thin scan ({len(out)} vs {len(prev['stocks'])} stocks) - keeping the previous file", file=sys.stderr)
            return
    except Exception: pass
    write_json(dict(generated=dt.datetime.now(dt.timezone.utc).isoformat(timespec="minutes"),
                    cols=["strike", "premium", "p_kept", "delta", "iv", "oi", "live", "spread"], stocks=out), OUT)
    print(f"stocks={len(out)} contracts={sum(len(s['rows']) for s in out)} retried={len(failed)}", file=sys.stderr)


if __name__ == "__main__":
    main()
