import math, time, operator, warnings, requests, numpy as np, pandas as pd, streamlit as st, yfinance as yf
warnings.filterwarnings("ignore")
st.set_page_config(page_title="NSE F&O AMT + Live Derivatives Scanner", layout="wide")

FNO_SYMBOLS = sorted(list(set((
    "PATANJALI","ANGELONE","CAMS","NAM-INDIA","LODHA","FORCEMOT","SUNPHARMA","GODREJPROP","KFINTECH","HDFCAMC",
    "COROMANDEL","NAVINFLUOR","FORTIS","MFSL","CDSL","CROMPTON","MANKIND","HINDALCO","TORNTPHARM","PRESTIGE",
    "360ONE","LAURUSLABS","SIEMENS","HDFCLIFE","BAJAJ-AUTO","LUPIN","ALKEM","AUBANK","BOSCHLTD","BAJAJFINSV",
    "DIVISLAB","SYRMA","ICICILIFE","M&M","LICI","FEDERALBNK","ADANIPOWER","DIXON","MAXHEALTH","INDUSINDBK",
    "HYUNDAI","POWERINDIA","PHOENIXLTD","MOTILALOFS","ABB","POWERGRID","BIOCON","OBEROIRLTY","PETRONET","HDFCBANK",
    "APOLLOHOSP","VBL","CIPLA","BSE","BEL","APARINDS","MPHASIS","COFORGE","ACUTAAS","CUB",
    "ASTRAL","BHARATFORG","BAJFINANCE","INDUSTOWER","ADANIENSOL","OFSS","PAGEIND","APLAPOLLO","UNITDSPR","MCX",
    "NATIONALUM","ASIANPAINT","PIDILITIND","POLICYBZR","ATHERENERG","KOTAKBANK","DRREDDY","EICHERMOT","ONGC","LTF",
    "LT","DELHIVERY","ICICIBANK","NTPC","NBCC","PERSISTENT","VOLTAS","VMM","ULTRACEMCO","BDL",
    "JSWSTEEL","JSWENERGY","BANDHANBNK","DLF","HAL","KEI","LTM","VEDL","TATAPOWER","ANANDRATHI",
    "CGPOWER","ZYDUSLIFE","NESTLEIND","POLYCAB","AUROPHARMA","KALYANKJIL","RELIANCE","TIINDIA","WAAREEENER","GODREJCP",
    "ABCAPITAL","INDHOTEL","TATASTEEL","TATACONSUM","RBLBANK","OIL","CUMMINSIND","CHOLAFIN","SBICARD","SONACOMS",
    "JIOFIN","DABUR","AXISBANK","AMBUJACEM","ICICIGI","NHPC","ADANIENT","BHARTIARTL","PFC","AMBER",
    "GAIL","DMART","COALINDIA","IDFCFIRSTB","PIIND","YESBANK","ADANIPORTS","NAUKRI","ENRIN","MUTHOOTFIN",
    "SAIL","IOC","CONCOR","BLUESTARCO","HINDUNILVR","ETERNAL","SUPREMEIND","TECHM","MARUTI","HAVELLS",
    "UJJIVANSFB","DATAPATTNS","SBILIFE","SOLARINDS","PGEL","WIPRO","RECLTD","JINDALSTEL","MAZDOCK","COCHINSHIP",
    "SHRIRAMFIN","NMDC","MOTHERSON","TITAN","HINDPETRO","ASHOKLEY","HCLTECH","RADICO","SHREECEM","RVNL",
    "SAGILITY","LICHSGFIN","SUZLON","GRASIM","ADANIGREEN","PNBHOUSING","BHEL","GVT&D","TCS","SBIN",
    "BRITANNIA","INFY","UNOMINDA","JUBLFOOD","MARICO","INDIGO","KAYNES","TMPV","BPCL","GODFRYPHLP",
    "ITC","SRF","INDIANB","NYKAA","IRFC","HINDZINC","TRENT","MANAPPURAM","TVSMOTOR","BANKBARODA",
    "COLPAL","GLENMARK","PREMIERENE","UPL","INOXWIND","KPITTECH","KARURVYSYA","MAHABANK","PAYTM","TATAELXSI",
    "IDEA","BANKINDIA","GMRAIRPORT","CANBK","PNB","HEROMOTOCO","UNIONBANK","SWIGGY"
))))

def calc_tpo_profile(df, tick_pct=0.0015):
    if df is None or len(df) < 3:
        return None
    lo, hi = float(df.get("Low").min()), float(df.get("High").max())
    if hi <= lo:
        return None
    tick = max(round(((lo + hi) / 2.0) * tick_pct, 2), 0.05)
    bins = np.arange(math.floor(lo / tick) * tick, math.ceil(hi / tick) * tick + tick * 0.5, tick, dtype=float)
    if len(bins) < 2:
        bins = np.array((lo, hi), dtype=float)
    tpo = pd.Series(0.0, index=bins)
    for row in df.loc[:, ("Low", "High")].itertuples(index=False):
        touched = bins[(bins >= float(row.Low)) & (bins <= float(row.High))]
        if len(touched):
            tpo.loc[touched] += 1.0
    if tpo.sum() <= 0:
        return None
    max_tpo = float(tpo.max())
    cands = tpo[tpo == max_tpo].index.to_list()
    mid = (lo + hi) / 2.0
    poc = float(min(cands, key=lambda x: abs(float(x) - mid)))
    ordered = list(tpo.index)
    idx = ordered.index(poc)
    l, r = idx, idx
    inc = float(tpo.iloc.__getitem__(idx))
    tgt = float(tpo.sum()) * 0.70
    while inc < tgt and (l > 0 or r < len(ordered) - 1):
        lv = float(tpo.iloc.__getitem__(l - 1)) if l > 0 else -1.0
        rv = float(tpo.iloc.__getitem__(r + 1)) if r < len(ordered) - 1 else -1.0
        if rv > lv:
            r += 1
            inc += rv
        elif lv > rv:
            l -= 1
            inc += lv
        else:
            if l > 0:
                l -= 1
                inc += lv
            if inc < tgt and r < len(ordered) - 1:
                r += 1
                inc += rv
    return {"val": float(ordered.__getitem__(l)), "poc": poc, "vah": float(ordered.__getitem__(r)), "low": lo, "high": hi}

def analyze_stock(sym, sdf):
    if sdf is None or sdf.empty:
        return None
    sdf = sdf.dropna(subset=("Open", "High", "Low", "Close")).copy()
    if len(sdf) < 30:
        return None
    sdf.index = pd.to_datetime(sdf.index).tz_convert("Asia/Kolkata")
    sdf["d"] = sdf.index.date
    dts = sorted(sdf.get("d").unique())
    if len(dts) < 3:
        return None
    today_df = sdf[sdf.get("d") == dts[-1]]
    yest_df = sdf[sdf.get("d") == dts[-2]]
    comp_df = sdf[sdf.get("d").isin(dts[-15:])]
    if len(today_df) < 2 or len(yest_df) < 10:
        return None

    y_prof = calc_tpo_profile(yest_df)
    c_prof = calc_tpo_profile(comp_df)
    if not y_prof or not c_prof:
        return None

    ib_bars = min(4, len(today_df))
    ibh = float(today_df.iloc[:ib_bars].get("High").max())
    ibl = float(today_df.iloc[:ib_bars].get("Low").min())
    c1 = float(today_df.get("Close").iloc[-1])
    c2 = float(today_df.get("Close").iloc[-2])
    t_hi = float(today_df.get("High").max())
    t_lo = float(today_df.get("Low").min())
    y_close = float(yest_df.get("Close").iloc[-1])
    day_chg_pct = ((c1 - y_close) / y_close) * 100.0

    y_avg_vol = float(yest_df.get("Volume").mean()) if "Volume" in yest_df else 0.0
    t_avg_vol = float(today_df.get("Volume").mean()) if "Volume" in today_df else 0.0
    rel_vol = round(t_avg_vol / y_avg_vol, 2) if y_avg_vol > 0 else 1.0

    setup = None
    score = 0
    if c1 > y_prof["vah"] and c2 > y_prof["vah"] and c1 > c_prof["vah"] and c1 > ibh and day_chg_pct >= 0.75:
        setup, score = "Bullish Breakout (15d + Prior VAH + IBH)", 95
    elif c1 < y_prof["val"] and c2 < y_prof["val"] and c1 < c_prof["val"] and c1 < ibl and day_chg_pct <= -0.75:
        setup, score = "Bearish Breakdown (15d + Prior VAL + IBL)", 95
    elif c1 > y_prof["vah"] and c2 > y_prof["vah"] and day_chg_pct >= 0.5:
        setup, score = "Accepted Above Prior VAH", 82
    elif c1 < y_prof["val"] and c2 < y_prof["val"] and day_chg_pct <= -0.5:
        setup, score = "Accepted Below Prior VAL", 82
    elif t_hi > y_prof["vah"] and c1 < y_prof["vah"] and c1 < ibh:
        setup, score = "Failed Breakout Rejection", 76
    elif t_lo < y_prof["val"] and c1 > y_prof["val"] and c1 > ibl:
        setup, score = "Failed Breakdown Rejection", 76

    if not setup:
        return None
    if rel_vol >= 1.5:
        score += 5
    elif rel_vol < 1.1:
        score -= 5

    return {
        "Symbol": sym,
        "LTP": round(c1, 2),
        "Day %": round(day_chg_pct, 2),
        "AMT Setup": setup,
        "Score": score,
        "Vol Ratio": rel_vol,
        "Prior VAL/POC/VAH": f"{y_prof['val']:.1f} | {y_prof['poc']:.1f} | {y_prof['vah']:.1f}",
        "15d Comp VA": f"{c_prof['val']:.1f} – {c_prof['vah']:.1f}",
        "1h IB": f"{ibl:.1f} – {ibh:.1f}"
    }

def init_nse_session():
    s = requests.Session()
    base_url = "https://www." + "nseindia.com"
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Accept": "application/json, text/plain, */*",
        "Accept-Language": "en-US,en;q=0.9",
        "Referer": base_url + "/option-chain"
    }
    s.headers.update(headers)
    try:
        s.get(base_url, timeout=8)
        time.sleep(0.5)
    except Exception:
        pass
    return s

def fetch_nse_derivatives_context(session, sym, ltp, day_pct):
    out = {"Futures OI": "N/A", "Top Call Wall": "N/A", "Top Put Wall": "N/A", "ATM IV %": "N/A", "ATM Spread %": "N/A"}
    base_url = "https://www." + "nseindia.com"
    q_sym = requests.utils.quote(sym)
    try:
        r_fut = session.get(base_url + "/api/quote-derivative?symbol=" + q_sym, timeout=8)
        if r_fut.status_code == 200:
            stocks = r_fut.json().get("stocks", list())
            futs = list(x for x in stocks if x.get("metadata", dict()).get("instrumentType") == "Stock Futures")
            if futs:
                futs.sort(key=lambda x: x.get("metadata", dict()).get("expiryDate", ""))
                first_fut = next(iter(futs))
                md = first_fut.get("marketDeptOrderBook", dict()).get("tradeInfo", dict())
                oi_chg = float(md.get("changeinOpenInterest", 0) or 0)
                oi_pct = float(md.get("pchangeinOpenInterest", 0) or 0)
                if day_pct > 0 and oi_chg > 0:
                    regime = "Long Buildup"
                elif day_pct < 0 and oi_chg > 0:
                    regime = "Short Buildup"
                elif day_pct > 0 and oi_chg < 0:
                    regime = "Short Covering"
                else:
                    regime = "Long Unwinding"
                out["Futures OI"] = f"{regime} ({oi_pct:+.1f}%)"
    except Exception:
        pass

    try:
        r_oc = session.get(base_url + "/api/option-chain-equities?symbol=" + q_sym, timeout=8)
        if r_oc.status_code == 200:
            rec = r_oc.json().get("records", dict())
            exps = rec.get("expiryDates", list())
            data = rec.get("data", list())
            if exps and data:
                cexp = next(iter(exps))
                rows = list(d for d in data if d.get("expiryDate") == cexp)
                ce_list, pe_list = list(), list()
                for d in rows:
                    k = float(d.get("strikePrice", 0))
                    if "CE" in d:
                        ce = d.get("CE")
                        ce_list.append((k, float(ce.get("openInterest", 0) or 0), float(ce.get("changeinOpenInterest", 0) or 0), float(ce.get("impliedVolatility", 0) or 0), float(ce.get("bidprice", 0) or 0), float(ce.get("askPrice", 0) or 0)))
                    if "PE" in d:
