
import time
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
import streamlit.components.v1 as components


IST = ZoneInfo("Asia/Kolkata")
EXPIRY_OPTIONS = [1, 2, 3, 4, 5, 10, 15]

ASSETS = {
    "CRYPTO IDX": {"yf": None, "tv": "CRYPTOCAP:TOTAL"},
    "MUMBAI MASALA INDEX": {"yf": None, "tv": "BSE:SENSEX"},
    "NUSANTARA COFFEE INDEX": {"yf": None, "tv": "ICEUS:KC1!"},
    "GUARANA BOOST INDEX": {"yf": None, "tv": "NASDAQ:NDX"},
    "AUD/USD": {"yf": "AUDUSD=X", "tv": "FX:AUDUSD"},
    "FC BARCELONE TOKEN": {"yf": "BAR-USD", "tv": "MEXC:BARUSDT"},
    "NZD/USD": {"yf": "NZDUSD=X", "tv": "FX:NZDUSD"},
    "ETHEREUM": {"yf": "ETH-USD", "tv": "BINANCE:ETHUSDT"},
    "GBP/USD": {"yf": "GBPUSD=X", "tv": "FX:GBPUSD"},
    "EUR/GBP": {"yf": "EURGBP=X", "tv": "FX:EURGBP"},
    "USD/JPY": {"yf": "JPY=X", "tv": "FX:USDJPY"},
    "AUD/CAD": {"yf": "AUDCAD=X", "tv": "FX:AUDCAD"},
    "EUR/USD": {"yf": "EURUSD=X", "tv": "FX:EURUSD"},
    "SOLANA": {"yf": "SOL-USD", "tv": "BINANCE:SOLUSDT"},
    "USD/CAD": {"yf": "CAD=X", "tv": "FX:USDCAD"},
    "BITCOIN CASH": {"yf": "BCH-USD", "tv": "BINANCE:BCHUSDT"},
    "KUSAMA": {"yf": "KSM-USD", "tv": "BINANCE:KSMUSDT"},
    "TONCOIN": {"yf": "TON11419-USD", "tv": "OKX:TONUSDT"},
    "AAVE": {"yf": "AAVE-USD", "tv": "BINANCE:AAVEUSDT"},
    "PANCAKE SWAP": {"yf": "CAKE-USD", "tv": "BINANCE:CAKEUSDT"},
    "UNISWAP": {"yf": "UNI-USD", "tv": "BINANCE:UNIUSDT"},
    "GBP/NZD": {"yf": "GBPNZD=X", "tv": "FX:GBPNZD"},
}

def ema(series, length):
    return series.ewm(span=length, adjust=False).mean()

def sma(series, length):
    return series.rolling(length).mean()

def rsi(series, length=14):
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(length).mean()
    avg_loss = loss.rolling(length).mean()
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))

def calculate_signal(df):
    if df is None or len(df) < 60:
        return "WAIT", 0, "No data", {}

    df = df.copy()
    df["SMA20"] = sma(df["Close"], 20)
    df["SMA50"] = sma(df["Close"], 50)
    df["EMA9"] = ema(df["Close"], 9)
    df["EMA21"] = ema(df["Close"], 21)
    df["RSI14"] = rsi(df["Close"], 14)

    df["MACD"] = ema(df["Close"], 12) - ema(df["Close"], 26)
    df["MACD_SIGNAL"] = ema(df["MACD"], 9)
    df["MACD_HIST"] = df["MACD"] - df["MACD_SIGNAL"]

    df["BB_MIDDLE"] = sma(df["Close"], 20)
    df["BB_STD"] = df["Close"].rolling(20).std()
    df["BB_UPPER"] = df["BB_MIDDLE"] + 2 * df["BB_STD"]
    df["BB_LOWER"] = df["BB_MIDDLE"] - 2 * df["BB_STD"]

    if "Volume" not in df.columns:
        df["Volume"] = 0
    df["VOL_SMA20"] = sma(df["Volume"], 20)

    last = df.iloc[-1]
    prev = df.iloc[-2]

    call_score, put_score = 0, 0
    details = {}

    close = float(last["Close"])
    open_ = float(last["Open"])
    rsi_value = float(last["RSI14"]) if not np.isnan(last["RSI14"]) else 50

    # RSI
    if 45 <= rsi_value <= 65 and rsi_value > float(prev["RSI14"]):
        call_score += 15
        details["RSI"] = "CALL"
    elif 35 <= rsi_value <= 55 and rsi_value < float(prev["RSI14"]):
        put_score += 15
        details["RSI"] = "PUT"
    else:
        details["RSI"] = "Neutral"

    # Moving average trend
    if close > float(last["SMA20"]) and close > float(last["SMA50"]):
        call_score += 15
        details["MA"] = "CALL"
    elif close < float(last["SMA20"]) and close < float(last["SMA50"]):
        put_score += 15
        details["MA"] = "PUT"
    else:
        details["MA"] = "Neutral"

    # SMA
    if float(last["SMA20"]) > float(last["SMA50"]):
        call_score += 12
        details["SMA"] = "CALL"
    elif float(last["SMA20"]) < float(last["SMA50"]):
        put_score += 12
        details["SMA"] = "PUT"
    else:
        details["SMA"] = "Neutral"

    # EMA
    if float(last["EMA9"]) > float(last["EMA21"]):
        call_score += 15
        details["EMA"] = "CALL"
    elif float(last["EMA9"]) < float(last["EMA21"]):
        put_score += 15
        details["EMA"] = "PUT"
    else:
        details["EMA"] = "Neutral"

    # MACD
    if float(last["MACD"]) > float(last["MACD_SIGNAL"]) and float(last["MACD_HIST"]) > float(prev["MACD_HIST"]):
        call_score += 18
        details["MACD"] = "CALL"
    elif float(last["MACD"]) < float(last["MACD_SIGNAL"]) and float(last["MACD_HIST"]) < float(prev["MACD_HIST"]):
        put_score += 18
        details["MACD"] = "PUT"
    else:
        details["MACD"] = "Neutral"

    # Bollinger Bands
    if close > float(last["BB_MIDDLE"]) and close < float(last["BB_UPPER"]):
        call_score += 12
        details["BB"] = "CALL"
    elif close < float(last["BB_MIDDLE"]) and close > float(last["BB_LOWER"]):
        put_score += 12
        details["BB"] = "PUT"
    elif close <= float(last["BB_LOWER"]):
        call_score += 8
        details["BB"] = "CALL reversal"
    elif close >= float(last["BB_UPPER"]):
        put_score += 8
        details["BB"] = "PUT reversal"
    else:
        details["BB"] = "Neutral"

    # Volume
    volume = float(last["Volume"]) if not np.isnan(last["Volume"]) else 0
    vol_avg = float(last["VOL_SMA20"]) if not np.isnan(last["VOL_SMA20"]) else 0
    green = close > open_
    red = close < open_

    if volume > vol_avg and green:
        call_score += 13
        details["VOLUME"] = "CALL"
    elif volume > vol_avg and red:
        put_score += 13
        details["VOLUME"] = "PUT"
    elif volume == 0:
        details["VOLUME"] = "No volume"
    else:
        details["VOLUME"] = "Weak"

    confidence = max(call_score, put_score)

    if call_score >= 70 and call_score > put_score:
        action = "CALL"
    elif put_score >= 70 and put_score > call_score:
        action = "PUT"
    else:
        action = "WAIT"

    reason = f"CALL {call_score} / PUT {put_score}"
    return action, min(confidence, 99), reason, details

def next_00_second_time(now):
    return now.replace(second=0, microsecond=0) + timedelta(minutes=1)

@st.cache_data(ttl=15, show_spinner=False)
def fetch_data(symbol, interval):
    if symbol is None:
        return pd.DataFrame()
    try:
        df = yf.download(symbol, period="1d", interval=interval, progress=False, auto_adjust=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [c[0] for c in df.columns]
        return df
    except Exception:
        return pd.DataFrame()

def scan_all_assets(candle_interval, expiry_min):
    now = datetime.now(IST)
    entry_time = next_00_second_time(now)
    expiry_time = entry_time + timedelta(minutes=int(expiry_min))

    rows = []
    details_map = {}

    for asset_name, item in ASSETS.items():
        df = fetch_data(item["yf"], candle_interval)
        action, confidence, reason, details = calculate_signal(df)
        details_map[asset_name] = details

        rows.append({
            "Asset": asset_name,
            "Action": action,
            "Confidence": confidence,
            "Place Time": entry_time.strftime("%H:%M:%S"),
            "Expiry Time": expiry_time.strftime("%H:%M:%S"),
            "Expiry": f"{expiry_min} min",
            "Analysis": reason,
            "RSI": details.get("RSI", "-"),
            "MA": details.get("MA", "-"),
            "SMA": details.get("SMA", "-"),
            "EMA": details.get("EMA", "-"),
            "MACD": details.get("MACD", "-"),
            "BB": details.get("BB", "-"),
            "Volume": details.get("VOLUME", "-"),
        })

    result = pd.DataFrame(rows)
    result["Rank"] = result["Confidence"].rank(method="first", ascending=False).astype(int)
    result = result.sort_values(["Action", "Confidence"], ascending=[True, False])
    return result, details_map

def tradingview_widget(tv_symbol, interval):
    return f"""
    <div class="tradingview-widget-container" style="height:560px;width:100%;">
      <div id="tradingview_chart" style="height:560px;width:100%;"></div>
      <script type="text/javascript" src="https://s3.tradingview.com/tv.js"></script>
      <script type="text/javascript">
      new TradingView.widget({{
        "autosize": true,
        "symbol": "{tv_symbol}",
        "interval": "{interval}",
        "timezone": "Asia/Kolkata",
        "theme": "dark",
        "style": "1",
        "locale": "en",
        "toolbar_bg": "#0b1220",
        "enable_publishing": false,
        "hide_top_toolbar": false,
        "hide_legend": false,
        "save_image": false,
        "container_id": "tradingview_chart"
      }});
      </script>
    </div>
    """

st.set_page_config(page_title="Binary Signal Scanner V5", page_icon="📊", layout="wide")
current_clock = datetime.now(IST).strftime("%H:%M:%S")

st.markdown(f"""
<style>
.stApp {{ background:#050816; color:white; }}
.clock-box {{
    position: fixed; top: 14px; right: 22px; z-index:999999;
    background:linear-gradient(135deg,#111827,#020617);
    color:#38bdf8; border:1px solid #334155; border-radius:14px;
    padding:10px 18px; font-size:24px; font-weight:900; letter-spacing:2px;
}}
.status-box {{
    background:#052e16; border:1px solid #22c55e; color:#bbf7d0;
    border-radius:12px; padding:10px 14px; font-weight:700;
}}
.signal-card {{
    background:linear-gradient(135deg,#10172a,#111827);
    border:1px solid #26324d; border-radius:18px; padding:18px;
}}
</style>
<div class="clock-box">{current_clock}</div>
""", unsafe_allow_html=True)

st.title("📊 Binary Multi-Asset Signal Scanner")
st.markdown('<div class="status-box">✅ Scanning all assets automatically | One chart preview + all signals table</div>', unsafe_allow_html=True)

with st.sidebar:
    st.header("Scanner Settings")
    selected_asset = st.selectbox("Chart preview asset", list(ASSETS.keys()))
    expiry_min = st.selectbox("Trade expiry", EXPIRY_OPTIONS, index=4)
    candle_interval = st.selectbox("Analysis timeframe", ["1m", "2m", "5m", "15m"], index=0)
    refresh_seconds = st.selectbox("Auto scan every", [5, 10, 15, 30, 60], index=1)
    only_signals = st.toggle("Show only CALL/PUT signals", value=False)
    st.warning("This is analysis only. It does not auto-trade.")

interval_map_tv = {"1m": "1", "2m": "2", "5m": "5", "15m": "15"}

with st.spinner("Scanning all assets together..."):
    scan_df, details_map = scan_all_assets(candle_interval, expiry_min)

signal_df = scan_df[scan_df["Action"].isin(["CALL", "PUT"])].copy()
best_signal = signal_df.sort_values("Confidence", ascending=False).head(1)

c1, c2, c3 = st.columns(3)
c1.metric("Total assets scanned", len(scan_df))
c2.metric("CALL/PUT signals found", len(signal_df))
if len(best_signal) > 0:
    c3.metric("Best signal", f"{best_signal.iloc[0]['Asset']} {best_signal.iloc[0]['Action']}", f"{best_signal.iloc[0]['Confidence']}%")
else:
    c3.metric("Best signal", "WAIT", "No strong signal")

st.subheader("Automatic Signals From All Assets")
show_df = signal_df if only_signals else scan_df
st.dataframe(
    show_df,
    use_container_width=True,
    hide_index=True,
)

if len(best_signal) > 0:
    st.success(
        f"Best signal: {best_signal.iloc[0]['Asset']} | {best_signal.iloc[0]['Action']} | "
        f"Place: {best_signal.iloc[0]['Place Time']} | Expiry: {best_signal.iloc[0]['Expiry Time']} | "
        f"Confidence: {best_signal.iloc[0]['Confidence']}%"
    )
else:
    st.info("No strong CALL/PUT right now. Scanner is checking automatically.")

st.subheader(f"Chart Preview: {selected_asset}")
components.html(tradingview_widget(ASSETS[selected_asset]["tv"], interval_map_tv[candle_interval]), height=580)

st.caption("Special Binomo index assets may not have free public data, so their signals may stay WAIT unless a public data source is available.")

time.sleep(int(refresh_seconds))
st.rerun()
