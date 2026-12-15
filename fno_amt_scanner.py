"""NSE F&O Auction Radar — daily, five-session and developing 30-minute profiles.

This is a watchlist scanner, not an execution or trade-signal system.
Market data: Yahoo Finance 30-minute candles. Symbols are NSE F&O equities.
"""
from __future__ import annotations

import math
import time
import warnings
from datetime import datetime

import requests
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

warnings.filterwarnings("ignore", category=FutureWarning)

st.set_page_config(
    page_title="NSE F&O Auction Radar",
    page_icon="📡",
    layout="wide",
)

# Retained from the previous scanner's F&O universe. Yahoo Finance symbols
# are constructed with the NSE .NS suffix.
FNO_SYMBOLS = sorted(set("""
PATANJALI ANGELONE CAMS NAM-INDIA LODHA FORCEMOT SUNPHARMA GODREJPROP KFINTECH HDFCAMC
COROMANDEL NAVINFLUOR FORTIS MFSL CDSL CROMPTON MANKIND HINDALCO TORNTPHARM PRESTIGE
360ONE LAURUSLABS SIEMENS HDFCLIFE BAJAJ-AUTO LUPIN ALKEM AUBANK BOSCHLTD BAJAJFINSV
DIVISLAB SYRMA ICICILIFE M&M LICI FEDERALBNK ADANIPOWER DIXON MAXHEALTH INDUSINDBK
HYUNDAI POWERINDIA PHOENIXLTD MOTILALOFS ABB POWERGRID BIOCON OBEROIRLTY PETRONET HDFCBANK
APOLLOHOSP VBL CIPLA BSE BEL APARINDS MPHASIS COFORGE ACUTAAS CUB
ASTRAL BHARATFORG BAJFINANCE INDUSTOWER ADANIENSOL OFSS PAGEIND APLAPOLLO UNITDSPR MCX
NATIONALUM ASIANPAINT PIDILITIND POLICYBZR ATHERENERG KOTAKBANK DRREDDY EICHERMOT ONGC LTF
LT DELHIVERY ICICIBANK NTPC NBCC PERSISTENT VOLTAS VMM ULTRACEMCO BDL
JSWSTEEL JSWENERGY BANDHANBNK DLF HAL KEI LTM VEDL TATAPOWER ANANDRATHI
CGPOWER ZYDUSLIFE NESTLEIND POLYCAB AUROPHARMA KALYANKJIL RELIANCE TIINDIA WAAREEENER GODREJCP
ABCAPITAL INDHOTEL TATASTEEL TATACONSUM RBLBANK OIL CUMMINSIND CHOLAFIN SBICARD SONACOMS
JIOFIN DABUR AXISBANK AMBUJACEM ICICIGI NHPC ADANIENT BHARTIARTL PFC AMBER
GAIL DMART COALINDIA IDFCFIRSTB PIIND YESBANK ADANIPORTS NAUKRI ENRIN MUTHOOTFIN
SAIL IOC CONCOR BLUESTARCO HINDUNILVR ETERNAL SUPREMEIND TECHM MARUTI HAVELLS
UJJIVANSFB DATAPATTNS SBILIFE SOLARINDS PGEL WIPRO RECLTD JINDALSTEL MAZDOCK COCHINSHIP
SHRIRAMFIN NMDC MOTHERSON TITAN HINDPETRO ASHOKLEY HCLTECH RADICO SHREECEM RVNL
SAGILITY LICHSGFIN SUZLON GRASIM ADANIGREEN PNBHOUSING BHEL GVT&D TCS SBIN
BRITANNIA INFY UNOMINDA JUBLFOOD MARICO INDIGO KAYNES TMPV BPCL GODFRYPHLP
ITC SRF INDIANB NYKAA IRFC HINDZINC TRENT MANAPPURAM TVSMOTOR BANKBARODA
COLPAL GLENMARK PREMIERENE UPL INOXWIND KPITTECH KARURVYSYA MAHABANK PAYTM TATAELXSI
IDEA BANKINDIA GMRAIRPORT CANBK PNB HEROMOTOCO UNIONBANK SWIGGY
""".split()))

INTERVAL = "30m"
HISTORY_PERIOD = "60d"
PROFILE_SESSIONS = 5
VALUE_AREA_FRACTION = 0.70
MIN_BARS_PER_SESSION = 8
MAX_BATCH_SIZE = 80


def _clean_ohlcv(frame: pd.DataFrame | None) -> pd.DataFrame:
    if frame is None or frame.empty:
        return pd.DataFrame()
    data = frame.copy()
    if isinstance(data.columns, pd.MultiIndex):
        # yfinance batch downloads are split into ticker frames before this call.
        data.columns = data.columns.get_level_values(0)
    required = ["Open", "High", "Low", "Close"]
    if not all(col in data.columns for col in required):
        return pd.DataFrame()
    data = data.dropna(subset=required)
    if data.empty:
        return data
    idx = pd.to_datetime(data.index)
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    data.index = idx.tz_convert("Asia/Kolkata")
    data = data[~data.index.duplicated(keep="last")].sort_index()
    data["Session"] = data.index.date
    if "Volume" not in data:
        data["Volume"] = 0.0
    data["Volume"] = pd.to_numeric(data["Volume"], errors="coerce").fillna(0)
    return data


def calc_tpo_profile(frame: pd.DataFrame) -> dict[str, float] | None:
    """Approximate TPO profile: each 30m bar contributes one count per price row."""
    if frame is None or len(frame) < 2:
        return None
    low = float(frame["Low"].min())
    high = float(frame["High"].max())
    if not np.isfinite(low + high) or high <= low:
        return None

    mid = (low + high) / 2
    row_size = max(round(mid * 0.0015, 2), 0.05)
    start = math.floor(low / row_size) * row_size
    stop = math.ceil(high / row_size) * row_size
    levels = np.arange(start, stop + row_size * 0.51, row_size)
    if len(levels) < 2:
        return None

    counts = np.zeros(len(levels), dtype=float)
    lows = frame["Low"].to_numpy(dtype=float)
    highs = frame["High"].to_numpy(dtype=float)
    for bar_low, bar_high in zip(lows, highs):
        first = max(0, int(np.searchsorted(levels, bar_low, side="left")))
        last = min(len(levels) - 1, int(np.searchsorted(levels, bar_high, side="right")) - 1)
        if last >= first:
            counts[first:last + 1] += 1

    if counts.sum() == 0:
        return None
    poc_idx = int(np.flatnonzero(counts == counts.max())[np.argmin(
        np.abs(levels[np.flatnonzero(counts == counts.max())] - mid)
    )])
    left = right = poc_idx
    included = counts[poc_idx]
    target = counts.sum() * VALUE_AREA_FRACTION
    while included < target and (left > 0 or right < len(levels) - 1):
        left_count = counts[left - 1] if left > 0 else -1
        right_count = counts[right + 1] if right < len(levels) - 1 else -1
        if right_count > left_count:
            right += 1
            included += counts[right]
        elif left_count > right_count:
            left -= 1
            included += counts[left]
        else:
            if left > 0:
                left -= 1
                included += counts[left]
            if included < target and right < len(levels) - 1:
                right += 1
                included += counts[right]

    return {
        "VAL": float(levels[left]),
        "POC": float(levels[poc_idx]),
        "VAH": float(levels[right]),
        "Low": low,
        "High": high,
    }


def _profile_text(profile: dict[str, float] | None) -> str:
    if not profile:
        return "Unavailable"
    return (
        f"{profile['VAL']:.2f} / {profile['POC']:.2f} / "
        f"{profile['VAH']:.2f}"
    )


def analyze_symbol(symbol: str, raw: pd.DataFrame) -> dict[str, Any] | None:
    data = _clean_ohlcv(raw)
    if data.empty or len(data) < 30:
        return None

    sessions = sorted(data["Session"].unique())
    if len(sessions) < 3:
        return None

    current_session = sessions[-1]
    current = data[data["Session"] == current_session]
    completed_sessions = sessions[:-1]
    if len(completed_sessions) < 2 or len(current) < 2:
        return None

    previous_session = completed_sessions[-1]
    previous = data[data["Session"] == previous_session]
    if len(previous) < MIN_BARS_PER_SESSION:
        return None

    composite_days = completed_sessions[-PROFILE_SESSIONS:]
    composite = data[data["Session"].isin(composite_days)]
    prev_profile = calc_tpo_profile(previous)
    composite_profile = calc_tpo_profile(composite)
    developing_profile = calc_tpo_profile(current)
    if not prev_profile or not composite_profile:
        return None

    last = float(current["Close"].iloc[-1])
    prior_close = float(previous["Close"].iloc[-1])
    if prior_close <= 0:
        return None
    day_change = (last / prior_close - 1) * 100

    # NSE regular session begins at 09:15 IST. First two 30m bars = 1h IB.
    ib = current.iloc[:2]
    ib_high = float(ib["High"].max())
    ib_low = float(ib["Low"].min())
    prior_vah, prior_val = prev_profile["VAH"], prev_profile["VAL"]
    comp_vah, comp_val = composite_profile["VAH"], composite_profile["VAL"]

    setup = "Inside prior value"
    bias = "Balanced / no directional acceptance"
    score = 35
    reason = "Price remains within the previous session's value area."

    if last > prior_vah and last > comp_vah:
        setup = "Acceptance above prior + 5-session value"
        bias = "Bullish auction"
        score, reason = 88, "Price is above both previous-day and five-session value."
    elif last < prior_val and last < comp_val:
        setup = "Acceptance below prior + 5-session value"
        bias = "Bearish auction"
        score, reason = 88, "Price is below both previous-day and five-session value."
    elif last > prior_vah:
        setup = "Above previous-day value"
        bias = "Bullish watch"
        score, reason = 72, "Price is above previous-day VAH; composite confirmation is absent."
    elif last < prior_val:
        setup = "Below previous-day value"
        bias = "Bearish watch"
        score, reason = 72, "Price is below previous-day VAL; composite confirmation is absent."
    elif float(current["High"].max()) > prior_vah and last <= prior_vah:
        setup = "Failed auction above value"
        bias = "Rejection / monitor"
        score, reason = 66, "Session traded above prior VAH but returned inside value."
    elif float(current["Low"].min()) < prior_val and last >= prior_val:
        setup = "Failed auction below value"
        bias = "Rejection / monitor"
        score, reason = 66, "Session traded below prior VAL but returned inside value."

    # Add context, not an independent directional trigger.
    if last > ib_high:
        score += 4
        reason += " Price is also above the developing 1h Initial Balance."
    elif last < ib_low:
        score += 4
        reason += " Price is also below the developing 1h Initial Balance."

    vol_prev = float(previous["Volume"].mean())
    vol_now = float(current["Volume"].mean())
    rel_volume = round(vol_now / vol_prev, 2) if vol_prev > 0 else np.nan
    if np.isfinite(rel_volume) and rel_volume >= 1.5:
        score += 4
        reason += " 30m volume pace is elevated versus the previous session."

    score = min(100, score)
    timestamp = data.index[-1]
    age_minutes = max(0, int((pd.Timestamp.now(tz="Asia/Kolkata") - timestamp).total_seconds() / 60))

    return {
        "Symbol": symbol,
        "LTP": round(last, 2),
        "Day %": round(day_change, 2),
        "Radar Score": score,
        "Priority": "High" if score >= 80 else "Watch" if score >= 65 else "Low",
        "Auction Bias": bias,
        "Market Structure": setup,
        "Why on radar": reason,
        "Previous Day VAL / POC / VAH": _profile_text(prev_profile),
        "5-Session VAL / POC / VAH": _profile_text(composite_profile),
        "Developing VAL / POC / VAH": _profile_text(developing_profile),
        "1h IB Low / High": f"{ib_low:.2f} / {ib_high:.2f}",
        "30m Bars Today": len(current),
        "Relative Volume Pace": rel_volume,
        "Last Candle IST": timestamp.strftime("%d-%b %H:%M"),
        "Data Age (min)": age_minutes,
    }


@st.cache_data(ttl=300, show_spinner=False)
def download_universe(symbols: tuple[str, ...]) -> tuple[dict[str, pd.DataFrame], list[str]]:
    """Batch download in manageable chunks; return data and per-symbol failures."""
    collected: dict[str, pd.DataFrame] = {}
    failures: list[str] = []
    for offset in range(0, len(symbols), MAX_BATCH_SIZE):
        batch = list(symbols[offset:offset + MAX_BATCH_SIZE])
        tickers = [f"{s}.NS" for s in batch]
        try:
            downloaded = yf.download(
                tickers=tickers,
                period=HISTORY_PERIOD,
                interval=INTERVAL,
                group_by="ticker",
                auto_adjust=False,
                threads=True,
                progress=False,
                timeout=25,
            )
            for symbol, ticker in zip(batch, tickers):
                try:
                    if isinstance(downloaded.columns, pd.MultiIndex):
                        if ticker in downloaded.columns.get_level_values(0):
                            frame = downloaded[ticker].copy()
                        elif ticker in downloaded.columns.get_level_values(-1):
                            frame = downloaded.xs(ticker, axis=1, level=-1).copy()
                        else:
                            frame = pd.DataFrame()
                    else:
                        frame = downloaded.copy() if len(batch) == 1 else pd.DataFrame()
                    if frame.empty:
                        failures.append(symbol)
                    else:
                        collected[symbol] = frame
                except Exception:
                    failures.append(symbol)
        except Exception:
            failures.extend(batch)
        time.sleep(0.25)
    return collected, sorted(set(failures))



NSE_BASE = "https://www.nseindia.com"
NSE_API = NSE_BASE + "/api"
NSE_TIMEOUT = 8


def _make_nse_session():
    """Create a browser-like NSE session; curl_cffi is optional."""
    try:
        from curl_cffi import requests as curl_requests
        session = curl_requests.Session(impersonate="chrome")
    except Exception:
        session = requests.Session()
    session.headers.update({
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
        "Accept": "application/json, text/plain, */*",
        "Accept-Language": "en-IN,en;q=0.9",
        "Referer": NSE_BASE + "/",
        "Origin": NSE_BASE,
        "X-Requested-With": "XMLHttpRequest",
        "Connection": "keep-alive",
    })
    try:
        # Match the working NIFTY collector: warm the option-chain page so
        # NSE/Akamai cookies are established before the JSON API requests.
        session.get(NSE_BASE + "/option-chain", timeout=NSE_TIMEOUT)
    except Exception:
        pass
    return session


@st.cache_resource(show_spinner=False)
def _nse_session():
    return _make_nse_session()


def _as_float(value):
    try:
        number = float(str(value).replace(",", "").replace("%", "").strip())
        return number if np.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def _nse_get_json(session, url, params=None):
    response = session.get(url, params=params, timeout=NSE_TIMEOUT)
    if response.status_code in (401, 403):
        # One bounded cookie refresh/retry, matching the NIFTY collector.
        session.get(NSE_BASE + "/option-chain", timeout=NSE_TIMEOUT)
        response = session.get(url, params=params, timeout=NSE_TIMEOUT)
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict):
        raise ValueError("NSE returned a non-object JSON response")
    return payload


def _futures_records(payload):
    """Normalize legacy quote-derivative and newer NextApi payloads."""
    if not isinstance(payload, dict):
        return []
    records = payload.get("stocks") or payload.get("data") or []
    if isinstance(records, dict):
        records = records.get("data", [])
    normalized = []
    for item in records if isinstance(records, list) else []:
        if not isinstance(item, dict):
            continue
        metadata = item.get("metadata") or {}
        trade = (item.get("marketDeptOrderBook") or {}).get("tradeInfo") or {}
        instrument = item.get("instrumentType") or metadata.get("instrumentType") or item.get("instrument")
        if instrument and "FUT" not in str(instrument).upper():
            continue
        expiry = item.get("expiryDate") or metadata.get("expiryDate")
        oi_change_pct = item.get("pchangeinOpenInterest") or trade.get("pchangeinOpenInterest") or metadata.get("pchangeinOpenInterest")
        price_change_pct = item.get("pChange") or item.get("pchange") or metadata.get("pChange") or metadata.get("pchange")
        if oi_change_pct is None:
            change = item.get("changeInOpenInterest") or trade.get("changeinOpenInterest")
            oi = item.get("openInterest") or trade.get("openInterest")
            change, oi = _as_float(change), _as_float(oi)
            if change is not None and oi not in (None, 0):
                oi_change_pct = change / (oi - change) * 100
        normalized.append({"expiry": expiry, "oi_pct": _as_float(oi_change_pct), "price_pct": _as_float(price_change_pct)})
    return normalized


def _get_front_month_future(session, symbol):
    try:
        payload = _nse_get_json(session, NSE_API + "/quote-derivative", {"symbol": symbol})
    except Exception:
        try:
            payload = _nse_get_json(session, NSE_API + "/NextApi/apiClient/GetQuoteApi", {
                "functionName": "getSymbolDerivativesData", "symbol": symbol
            })
        except Exception:
            return None
    futures = _futures_records(payload)
    if not futures:
        try:
            payload = _nse_get_json(session, NSE_API + "/NextApi/apiClient/GetQuoteApi", {"functionName": "getSymbolDerivativesData", "symbol": symbol})
            futures = _futures_records(payload)
        except Exception:
            return None
    if not futures:
        return None
    today = pd.Timestamp.now(tz="Asia/Kolkata").date()

    def expiry_key(item):
        try:
            return pd.to_datetime(item.get("expiry"), dayfirst=True).date()
        except Exception:
            return pd.Timestamp.max.date()

    valid = [x for x in futures if x.get("expiry") and expiry_key(x) >= today]
    selected = min(valid or futures, key=expiry_key)
    oi_pct, price_pct = selected.get("oi_pct"), selected.get("price_pct")
    if oi_pct is None:
        return {"position": "Unavailable", "oi_label": "Unavailable"}
    if price_pct is None:
        position = "OI change only; price change unavailable"
    elif oi_pct > 0 and price_pct > 0:
        position = "Long Buildup"
    elif oi_pct > 0 and price_pct < 0:
        position = "Short Buildup"
    elif oi_pct < 0 and price_pct > 0:
        position = "Short Covering"
    elif oi_pct < 0 and price_pct < 0:
        position = "Long Unwinding"
    else:
        position = "Flat / mixed"
    return {"position": position, "oi_label": f"{oi_pct:+.2f}%"}


def _option_chain_metrics(session, symbol):
    """Fetch the nearest-expiry equity chain through NSE's current v3 flow."""
    contract_info = _nse_get_json(
        session,
        NSE_API + "/option-chain-contract-info",
        {"symbol": symbol},
    )
    expiry_dates = (
        contract_info.get("expiryDates")
        or (contract_info.get("records") or {}).get("expiryDates")
        or []
    )
    if not expiry_dates:
        raise ValueError("NSE contract-info response contains no expiryDates")

    # NSE's contract-info endpoint returns the nearest expiry first.
    nearest_expiry = expiry_dates[0]
    payload = _nse_get_json(
        session,
        NSE_API + "/option-chain-v3",
        {"type": "Equity", "symbol": symbol, "expiry": nearest_expiry},
    )
    records = payload.get("records") or {}
    chain = records.get("data") or payload.get("data") or []
    if not isinstance(chain, list) or not chain:
        raise ValueError("NSE option-chain-v3 response contains no records.data")

    underlying = _as_float(
        records.get("underlyingValue", payload.get("underlyingValue"))
    )
    if underlying is None:
        raise ValueError("NSE option-chain-v3 response has no underlyingValue")

    def leg_value(row, side, *keys):
        leg = row.get(side) or {}
        for key in keys:
            value = _as_float(leg.get(key))
            if value is not None:
                return value
        return None

    calls = [
        (row, leg_value(row, "CE", "openInterest"))
        for row in chain if isinstance(row, dict)
    ]
    puts = [
        (row, leg_value(row, "PE", "openInterest"))
        for row in chain if isinstance(row, dict)
    ]
    calls = [(row, oi) for row, oi in calls if oi is not None]
    puts = [(row, oi) for row, oi in puts if oi is not None]
    call_wall = max(calls, key=lambda item: item[1]) if calls else None
    put_wall = max(puts, key=lambda item: item[1]) if puts else None

    def wall_text(pair, side):
        if not pair:
            return "Unavailable"
        row, oi = pair
        change = leg_value(row, side, "changeinOpenInterest")
        change_text = f"{change:+,.0f}" if change is not None else "n/a"
        strike = _as_float(row.get("strikePrice")) or 0
        return f"{strike:g} ({oi:,.0f} | {change_text})"

    valid_rows = [
        row for row in chain
        if isinstance(row, dict) and _as_float(row.get("strikePrice")) is not None
    ]
    atm_row = min(
        valid_rows,
        key=lambda row: abs(float(row["strikePrice"]) - underlying),
    ) if valid_rows else None

    iv_values, spreads = [], []
    if atm_row:
        for side in ("CE", "PE"):
            iv = leg_value(atm_row, side, "impliedVolatility")
            if iv is not None and iv > 0:
                iv_values.append(iv)

            bid = leg_value(atm_row, side, "bidprice", "bidPrice", "buyPrice1")
            ask = leg_value(atm_row, side, "askPrice", "askprice", "sellPrice1")
            if bid is not None and ask is not None and bid >= 0 and ask >= bid:
                midpoint = (bid + ask) / 2
                if midpoint > 0:
                    spreads.append((ask - bid) / midpoint * 100)

    return {
        "call_wall": wall_text(call_wall, "CE"),
        "put_wall": wall_text(put_wall, "PE"),
        "atm_iv": f"{np.mean(iv_values):.2f}%" if iv_values else "Unavailable",
        "atm_spread": f"{np.mean(spreads):.2f}%" if spreads else "Unavailable",
    }


@st.cache_data(ttl=60, show_spinner=False)
def _enrich_one_symbol(symbol):
    """Short-lived per-symbol cache avoids repeat NSE calls on app reruns."""
    session = _nse_session()
    result = {
        "Futures Positioning (% OI Δ)": "Unavailable",
        "Top Call Wall": "Unavailable",
        "Top Put Wall": "Unavailable",
        "ATM IV %": "Unavailable",
        "ATM Bid-Ask Spread %": "Unavailable",
    }
    try:
        future = _get_front_month_future(session, symbol)
        if future:
            result["Futures Positioning (% OI Δ)"] = f"{future['position']} ({future['oi_label']})"
    except Exception:
        pass
    try:
        options = _option_chain_metrics(session, symbol)
        for key, column in {
            "call_wall": "Top Call Wall", "put_wall": "Top Put Wall",
            "atm_iv": "ATM IV %", "atm_spread": "ATM Bid-Ask Spread %",
        }.items():
            if options.get(key):
                result[column] = options[key]
    except Exception:
        pass
    return result

def main() -> None:
    st.title("📡 NSE F&O Auction Radar")
    st.caption(
        "Scans the retained F&O equity universe using 30-minute candles. "
        "Daily and five-session profiles provide context; the developing "
        "30-minute profile detects current auction behaviour."
    )

    with st.sidebar:
        st.subheader("Scanner controls")
        max_rows = st.selectbox("Radar shortlist", [10, 15, 20, 30], index=1)
        min_score = st.slider("Minimum radar score", 0, 100, 60, 5)
        enable_stage2 = st.toggle("Enable live NSE Futures OI & Options check", value=True)
        force_refresh = st.button("Refresh market data", use_container_width=True)
        st.caption(f"Universe: {len(FNO_SYMBOLS)} configured symbols")
        st.caption("Data: Yahoo Finance · 30m · up to 60 days")
        st.caption("Profile: 70% TPO value area")

    if force_refresh:
        st.cache_data.clear()

    with st.spinner(f"Downloading 30-minute candles for {len(FNO_SYMBOLS)} F&O stocks…"):
        market_data, failures = download_universe(tuple(FNO_SYMBOLS))

    results: list[dict[str, Any]] = []
    progress = st.progress(0, text="Calculating auction profiles…")
    total = max(1, len(market_data))
    for number, (symbol, frame) in enumerate(market_data.items(), start=1):
        try:
            item = analyze_symbol(symbol, frame)
            if item:
                results.append(item)
        except Exception:
            failures.append(symbol)
        progress.progress(min(number / total, 1.0), text=f"Analysed {number}/{total}")
    progress.empty()

    if not results:
        st.error(
            "No usable radar candidates were produced. Check Yahoo Finance "
            "availability, market hours and the data coverage shown below."
        )
        st.info(f"Downloaded data for {len(market_data)} symbols; {len(failures)} unavailable.")
        return

    radar = pd.DataFrame(results).sort_values(
        ["Radar Score", "Data Age (min)"], ascending=[False, True]
    )
    fresh = radar[radar["Data Age (min)"] <= 90].copy()
    stale_count = len(radar) - len(fresh)
    shortlist = fresh[fresh["Radar Score"] >= min_score].head(max_rows)

    stage2_columns = [
        "Futures Positioning (% OI Δ)", "Top Call Wall", "Top Put Wall",
        "ATM IV %", "ATM Bid-Ask Spread %",
    ]
    for column in stage2_columns:
        shortlist[column] = "Disabled" if not enable_stage2 else "Unavailable"
    if enable_stage2 and not shortlist.empty:
        stage2_progress = st.progress(0, text="Checking NSE derivatives for shortlisted stocks…")
        stage2_rows = []
        symbols_to_check = shortlist["Symbol"].tolist()[:max_rows]
        for idx, symbol in enumerate(symbols_to_check):
            stage2_rows.append(_enrich_one_symbol(symbol))
            stage2_progress.progress((idx + 1) / len(symbols_to_check), text=f"NSE derivatives: {idx + 1}/{len(symbols_to_check)}")
            if idx + 1 < len(symbols_to_check):
                time.sleep(0.35)
        stage2_progress.empty()
        for column in stage2_columns:
            shortlist[column] = [item.get(column, "Unavailable") for item in stage2_rows]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Universe", len(FNO_SYMBOLS))
    c2.metric("Data received", len(market_data))
    c3.metric("Stocks with structure", len(radar))
    c4.metric("Fresh radar candidates", len(shortlist))

    if stale_count:
        st.warning(f"{stale_count} analysed stocks have candles older than 90 minutes. They are excluded from the fresh shortlist.")
    if failures:
        with st.expander(f"Data unavailable for {len(set(failures))} symbols"):
            st.write(", ".join(sorted(set(failures))))

    st.subheader("Priority watchlist")
    if shortlist.empty:
        st.info("No fresh stocks meet the selected score threshold. Lower the threshold or review the full scan.")
    else:
        display_cols = [
            "Symbol", "LTP", "Day %", "Radar Score", "Priority",
            "Auction Bias", "Market Structure", "Previous Day VAL / POC / VAH",
            "5-Session VAL / POC / VAH", "Developing VAL / POC / VAH",
            "1h IB Low / High", "30m Bars Today", "Relative Volume Pace",
            "Last Candle IST", "Data Age (min)", *stage2_columns,
        ]
        st.dataframe(
            shortlist[display_cols],
            use_container_width=True,
            hide_index=True,
            column_config={
                "Radar Score": st.column_config.ProgressColumn(
                    "Radar Score", min_value=0, max_value=100, format="%d"
                ),
                "Day %": st.column_config.NumberColumn(format="%.2f%%"),
                "Relative Volume Pace": st.column_config.NumberColumn(format="%.2fx"),
            },
        )

        st.subheader("Why each stock is on the radar")
        for row in shortlist.to_dict("records"):
            with st.expander(
                f"{row['Symbol']} · {row['Auction Bias']} · "
                f"Score {row['Radar Score']}/100"
            ):
                st.write(row["Why on radar"])
                st.markdown("**Stage 2 · Live NSE derivatives confirmation**")
                for column in stage2_columns:
                    st.write("**{}:** {}".format(column, row.get(column, "Unavailable")))
                st.write(f"**Structure:** {row['Market Structure']}")
                st.write(f"**Previous day value (VAL / POC / VAH):** {row['Previous Day VAL / POC / VAH']}")
                st.write(f"**Five-session value:** {row['5-Session VAL / POC / VAH']}")
                st.write(f"**Developing 30m value:** {row['Developing VAL / POC / VAH']}")

    with st.expander("Full scan results"):
        st.dataframe(radar, use_container_width=True, hide_index=True)

    st.caption(
        "Important: This is an auction-structure watchlist, not a buy/sell "
        "recommendation. Yahoo Finance candles may be delayed or incomplete. "
        "NSE Stage-2 fields are best-effort live checks and may be unavailable "
        "when NSE blocks requests or times out; they are not guaranteed real-time."
    )


if __name__ == "__main__":
    main()

# Syntax validation is enforced by .github/workflows/scanner-syntax-check.yml
