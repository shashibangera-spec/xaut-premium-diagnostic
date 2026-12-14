"""NSE F&O Auction Radar — daily, five-session and developing 30-minute profiles.

This is a watchlist scanner, not an execution or trade-signal system.
Market data: Yahoo Finance 30-minute candles. Symbols are NSE F&O equities.
"""
from __future__ import annotations

import math
import time
import warnings
from datetime import datetime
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
            "Last Candle IST", "Data Age (min)",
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
                st.write(f"**Structure:** {row['Market Structure']}")
                st.write(f"**Previous day value (VAL / POC / VAH):** {row['Previous Day VAL / POC / VAH']}")
                st.write(f"**Five-session value:** {row['5-Session VAL / POC / VAH']}")
                st.write(f"**Developing 30m value:** {row['Developing VAL / POC / VAH']}")

    with st.expander("Full scan results"):
        st.dataframe(radar, use_container_width=True, hide_index=True)

    st.caption(
        "Important: This is an auction-structure watchlist, not a buy/sell "
        "recommendation. Yahoo Finance data may be delayed, incomplete or "
        "unavailable. Option-chain and futures OI confirmation are not yet "
        "included in this rebuilt first version."
    )


if __name__ == "__main__":
    main()

# Syntax validation is enforced by .github/workflows/scanner-syntax-check.yml
