import os
from datetime import datetime, timedelta, timezone
import pandas as pd
import requests
import yfinance as yf

BOT_TOKEN = os.environ["TELEGRAM_BOT_TOKEN"]
CHAT_ID = os.environ["TELEGRAM_CHAT_ID"]
IS_MANUAL_TEST = os.getenv("GITHUB_EVENT_NAME") == "workflow_dispatch"

IST = timezone(timedelta(hours=5, minutes=30))
SYMBOLS = {
    "NIFTY": "^NSEI",
    "BANKNIFTY": "^NSEBANK",
}


def send_telegram(text: str) -> None:
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    requests.post(
        url,
        json={"chat_id": CHAT_ID, "text": text, "parse_mode": "HTML"},
        timeout=15,
    ).raise_for_status()


def calc_rsi(close: pd.Series, length: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / length, min_periods=length, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / length, min_periods=length, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, pd.NA)
    return 100 - (100 / (1 + rs))


def get_zone(ts_ist: datetime) -> str:
    hm = ts_ist.hour * 60 + ts_ist.minute
    if 9 * 60 + 15 <= hm < 11 * 60 + 30:
        return "Zone 1 (9:15-11:30 - Best)"
    if 11 * 60 + 30 <= hm < 13 * 60 + 30:
        return "Zone 2 (11:30-1:30)"
    return "Zone 3 (1:30-3:30)"


def check_symbol(name: str, ticker: str) -> tuple[list[str], str]:
    df = yf.download(ticker, period="5d", interval="15m", progress=False, auto_adjust=False)
    if df.empty or len(df) < 20:
        return [], f"{name}: Data unavailable"

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df.dropna(subset=["High", "Low", "Close"]).copy()
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC").tz_convert(IST)
    else:
        df.index = df.index.tz_convert(IST)

    # Drop the latest candle if it is still forming (< 14 mins old)
    now_ist = datetime.now(IST)
    if (now_ist - df.index[-1]) < timedelta(minutes=14):
        df = df.iloc[:-1]

    df["RSI"] = calc_rsi(df["Close"], 14)
    df["SMA8"] = df["Close"].rolling(8).mean()

    prev = df.iloc[-2]
    curr = df.iloc[-1]
    candle_time = df.index[-1]
    time_str = candle_time.strftime("%d %b %I:%M %p IST")
    zone = get_zone(candle_time)

    alerts = []
    high, low, close = float(curr["High"]), float(curr["Low"]), float(curr["Close"])
    bar_size = high - low

    # 1. Bullish Alert Bar (RSI crosses above 60)
    if prev["RSI"] <= 60 < curr["RSI"]:
        t1 = high + bar_size
        t2 = high + 2 * bar_size
        t3 = high + 3 * bar_size
        alerts.append(
            f"🟢 <b>{name} 15m BULLISH ALERT (RSI > 60)</b>\n"
            f"Time: {time_str} | {zone}\n"
            f"RSI: {curr['RSI']:.1f}\n"
            f"Buy Above: <b>{high:.2f}</b> | SL: <b>{low:.2f}</b>\n"
            f"T1: {t1:.2f} | T2: {t2:.2f} | T3: {t3:.2f}\n"
            f"<i>Check ATM CE 15m chart for RSI > 60 confirmation.</i>"
        )

    # 2. Bearish Signal (RSI crosses below 40)
    if prev["RSI"] >= 40 > curr["RSI"]:
        alerts.append(
            f"🔴 <b>{name} 15m BEARISH SIGNAL (RSI < 40)</b>\n"
            f"Time: {time_str} | {zone}\n"
            f"RSI: {curr['RSI']:.1f} | Close: {close:.2f}\n"
            f"<i>Check ATM PE 15m chart for RSI > 60 Alert Bar.</i>"
        )

    # 3. 8 SMA Trailing Exit
    if prev["Close"] >= prev["SMA8"] and curr["Close"] < curr["SMA8"]:
        alerts.append(
            f"⚠️ <b>{name} 15m EXIT SIGNAL (Below 8 SMA)</b>\n"
            f"Time: {time_str}\n"
            f"Close: {close:.2f} | 8 SMA: {curr['SMA8']:.2f}"
        )

    summary = f"{name}: Close {close:.2f} | RSI {curr['RSI']:.1f} | 8 SMA {curr['SMA8']:.2f}"
    return alerts, summary


def main() -> None:
    all_alerts = []
    summaries = []

    for name, ticker in SYMBOLS.items():
        alerts, summary = check_symbol(name, ticker)
        all_alerts.extend(alerts)
        summaries.append(summary)

    if all_alerts:
        send_telegram("\n\n".join(all_alerts))
    elif IS_MANUAL_TEST:
        send_telegram(
            "✅ <b>NIFTY & BANKNIFTY Alert Bot is Live!</b>\n"
            "No new 15m crossover on the latest closed candle.\n\n"
            + "\n".join(summaries)
        )


if __name__ == "__main__":
    main()
