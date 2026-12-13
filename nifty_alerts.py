import os
from datetime import datetime, timedelta, timezone
import pandas as pd
import requests
import yfinance as yf

BOT_TOKEN = os.environ["TELEGRAM_BOT_TOKEN"]
CHAT_ID = os.environ["TELEGRAM_CHAT_ID"]
IS_MANUAL_TEST = os.getenv("GITHUB_EVENT_NAME") == "workflow_dispatch"
SEND_SAMPLE = os.getenv("SEND_SAMPLE", "").lower() == "true"

IST = timezone(timedelta(hours=5, minutes=30))
SYMBOLS = {
    "NIFTY": {"ticker": "^NSEI", "step": 50},
    "BANKNIFTY": {"ticker": "^NSEBANK", "step": 100},
}


def send_telegram(text: str) -> None:
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    resp = requests.post(
        url,
        json={"chat_id": CHAT_ID, "text": text, "parse_mode": "HTML"},
        timeout=15,
    )
    if not resp.ok:
        raise RuntimeError(f"Telegram API error {resp.status_code}: {resp.text}")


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


def get_atm_strike(price: float, step: int) -> int:
    return int(round(price / step) * step)


def check_symbol(name: str, cfg: dict) -> tuple[list[str], str, dict]:
    ticker = cfg["ticker"]
    step = cfg["step"]

    df = yf.download(ticker, period="5d", interval="15m", progress=False, auto_adjust=False)
    if df.empty or len(df) < 20:
        return [], f"{name}: Data unavailable", {}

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
    bar_size = max(high - low, 10.0)
    atm_strike = get_atm_strike(close, step)

    # 1. Bullish Alert Bar (RSI crosses above 60) -> Watch ATM CE
    if prev["RSI"] <= 60 < curr["RSI"]:
        t1 = high + bar_size
        t2 = high + 2 * bar_size
        t3 = high + 3 * bar_size
        alerts.append(
            f"🟢 <b>{name} 15m BULLISH (RSI &gt; 60)</b>\n"
            f"📌 <b>ATM Call to Open: {name} {atm_strike} CE</b>\n"
            f"Time: {time_str} | {zone}\n"
            f"Spot: {close:.2f} | RSI: {curr['RSI']:.1f}\n"
            f"Index Buy Above: <b>{high:.2f}</b> | SL: <b>{low:.2f}</b>\n"
            f"Index Targets: T1 {t1:.2f} | T2 {t2:.2f} | T3 {t3:.2f}\n"
            f"<i>Open {name} {atm_strike} CE (15m) on Kite &amp; enter above option Alert Bar High if option RSI &gt; 60.</i>"
        )

    # 2. Bearish Signal (RSI crosses below 40) -> Watch ATM PE
    if prev["RSI"] >= 40 > curr["RSI"]:
        t1 = low - bar_size
        t2 = low - 2 * bar_size
        t3 = low - 3 * bar_size
        alerts.append(
            f"🔴 <b>{name} 15m BEARISH (RSI &lt; 40)</b>\n"
            f"📌 <b>ATM Put to Open: {name} {atm_strike} PE</b>\n"
            f"Time: {time_str} | {zone}\n"
            f"Spot: {close:.2f} | RSI: {curr['RSI']:.1f}\n"
            f"Index Below: <b>{low:.2f}</b> | SL: <b>{high:.2f}</b>\n"
            f"Index Targets: T1 {t1:.2f} | T2 {t2:.2f} | T3 {t3:.2f}\n"
            f"<i>Open {name} {atm_strike} PE (15m) on Kite &amp; enter above option Alert Bar High if option RSI &gt; 60.</i>"
        )

    # 3. 8 SMA Trailing Exit
    if prev["Close"] >= prev["SMA8"] and curr["Close"] < curr["SMA8"]:
        alerts.append(
            f"⚠️ <b>{name} 15m EXIT SIGNAL (Below 8 SMA)</b>\n"
            f"Time: {time_str}\n"
            f"Spot: {close:.2f} | 8 SMA: {curr['SMA8']:.2f} | ATM: {atm_strike}"
        )

    summary = f"{name}: {close:.2f} | ATM {atm_strike} | RSI {curr['RSI']:.1f} | 8 SMA {curr['SMA8']:.2f}"
    snap = {"high": high, "low": low, "close": close, "bar_size": bar_size, "atm": atm_strike, "time": time_str}
    return alerts, summary, snap


def main() -> None:
    all_alerts = []
    summaries = []
    snaps = {}

    for name, cfg in SYMBOLS.items():
        alerts, summary, snap = check_symbol(name, cfg)
        all_alerts.extend(alerts)
        summaries.append(summary)
        if snap:
            snaps[name] = snap

    if SEND_SAMPLE:
        sample_parts = ["🧪 <b>SAMPLE ALERTS (Preview Only — Not a Live Trade Signal)</b>"]
        if "NIFTY" in snaps:
            s = snaps["NIFTY"]
            t1, t2, t3 = s["high"] + s["bar_size"], s["high"] + 2 * s["bar_size"], s["high"] + 3 * s["bar_size"]
            sample_parts.append(
                f"🟢 <b>NIFTY 15m BULLISH (RSI &gt; 60)</b>\n"
                f"📌 <b>ATM Call to Open: NIFTY {s['atm']} CE</b>\n"
                f"Time: {s['time']} | Zone 1 (9:15-11:30 - Best)\n"
                f"Spot: {s['close']:.2f} | RSI: 62.4\n"
                f"Index Buy Above: <b>{s['high']:.2f}</b> | SL: <b>{s['low']:.2f}</b>\n"
                f"Index Targets: T1 {t1:.2f} | T2 {t2:.2f} | T3 {t3:.2f}\n"
                f"<i>Open NIFTY {s['atm']} CE (15m) on Kite &amp; enter above option Alert Bar High if option RSI &gt; 60.</i>"
            )
        if "BANKNIFTY" in snaps:
            s = snaps["BANKNIFTY"]
            t1, t2, t3 = s["low"] - s["bar_size"], s["low"] - 2 * s["bar_size"], s["low"] - 3 * s["bar_size"]
            sample_parts.append(
                f"🔴 <b>BANKNIFTY 15m BEARISH (RSI &lt; 40)</b>\n"
                f"📌 <b>ATM Put to Open: BANKNIFTY {s['atm']} PE</b>\n"
                f"Time: {s['time']} | Zone 1 (9:15-11:30 - Best)\n"
                f"Spot: {s['close']:.2f} | RSI: 38.2\n"
                f"Index Below: <b>{s['low']:.2f}</b> | SL: <b>{s['high']:.2f}</b>\n"
                f"Index Targets: T1 {t1:.2f} | T2 {t2:.2f} | T3 {t3:.2f}\n"
                f"<i>Open BANKNIFTY {s['atm']} PE (15m) on Kite &amp; enter above option Alert Bar High if option RSI &gt; 60.</i>"
            )
        send_telegram("\n\n".join(sample_parts))
        return

    if all_alerts:
        send_telegram("\n\n".join(all_alerts))
    elif IS_MANUAL_TEST:
        send_telegram(
            "✅ <b>NIFTY &amp; BANKNIFTY Alert Bot Updated!</b>\n"
            "Now includes automatic ATM CE/PE strike suggestions.\n\n"
            + "\n".join(summaries)
        )


if __name__ == "__main__":
    main()
