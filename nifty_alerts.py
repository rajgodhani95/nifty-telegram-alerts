import os
import time
from datetime import datetime, timedelta, timezone
import pandas as pd
import requests
import yfinance as yf

BOT_TOKEN = os.environ["TELEGRAM_BOT_TOKEN"]
CHAT_ID = os.environ["TELEGRAM_CHAT_ID"]
EVENT_NAME = os.getenv("GITHUB_EVENT_NAME", "")
IS_MANUAL_TEST = EVENT_NAME == "workflow_dispatch"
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


def check_symbol(name: str, cfg: dict, today_only: bool = False) -> tuple[list[str], str, dict]:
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

    now_ist = datetime.now(IST)
    if (now_ist - df.index[-1]) < timedelta(minutes=14):
        df = df.iloc[:-1]

    if len(df) < 20:
        return [], f"{name}: Insufficient candles", {}

    df["RSI"] = calc_rsi(df["Close"], 14)
    df["SMA8"] = df["Close"].rolling(8).mean()

    prev = df.iloc[-2]
    curr = df.iloc[-1]
    candle_time = df.index[-1].to_pydatetime()
    time_str = candle_time.strftime("%d %b %I:%M %p IST")
    zone = get_zone(candle_time)

    high, low, close = float(curr["High"]), float(curr["Low"]), float(curr["Close"])
    bar_size = max(high - low, 10.0)
    atm_strike = get_atm_strike(close, step)
    summary = f"{name} ({time_str}): {close:.2f} | ATM {atm_strike} | RSI {curr['RSI']:.1f} | 8 SMA {curr['SMA8']:.2f}"
    snap = {
        "high": high,
        "low": low,
        "close": close,
        "bar_size": bar_size,
        "atm": atm_strike,
        "time": time_str,
        "candle_ts": candle_time,
    }

    if today_only and candle_time.date() != now_ist.date():
        return [], f"{summary} [no candle from today yet]", snap

    alerts = []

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

    return alerts, summary, snap


def run_manual_once() -> None:
    all_alerts = []
    summaries = []
    snaps = {}

    for name, cfg in SYMBOLS.items():
        alerts, summary, snap = check_symbol(name, cfg, today_only=False)
        print(summary, flush=True)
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
    else:
        send_telegram(
            "✅ <b>NIFTY &amp; BANKNIFTY Live Session Monitor Ready!</b>\n"
            "Will now check every exact 15m close (9:30 AM – 3:30 PM IST).\n\n"
            + "\n".join(summaries)
        )


def build_session_slots(now_ist: datetime) -> tuple[str, list[datetime]]:
    base = now_ist.replace(second=0, microsecond=0)
    if now_ist.hour < 12 or (now_ist.hour == 12 and now_ist.minute < 35):
        label = "Morning Session (9:30 AM – 12:30 PM IST)"
        times = [
            (9, 30), (9, 45), (10, 0), (10, 15), (10, 30), (10, 45),
            (11, 0), (11, 15), (11, 30), (11, 45), (12, 0), (12, 15), (12, 30),
        ]
    else:
        label = "Afternoon Session (12:45 PM – 3:30 PM IST)"
        times = [
            (12, 45), (13, 0), (13, 15), (13, 30), (13, 45),
            (14, 0), (14, 15), (14, 30), (14, 45), (15, 0), (15, 15), (15, 30),
        ]
    # Check 45 seconds after each 15m close so Yahoo Finance publishes the closed bar
    slots = [base.replace(hour=h, minute=m, second=45) for h, m in times]
    return label, slots


def run_live_session() -> None:
    now_ist = datetime.now(IST)
    label, slots = build_session_slots(now_ist)
    print(f"Starting {label} at {now_ist.strftime('%I:%M:%S %p IST')}", flush=True)

    if "Morning" in label:
        try:
            send_telegram(f"🔔 <b>NIFTY &amp; BANKNIFTY Alert Monitor Active</b>\n{label}")
        except Exception as exc:
            print(f"Startup ping failed: {exc}", flush=True)

    alerted_keys: set[tuple[str, str]] = set()

    for slot in slots:
        now_ist = datetime.now(IST)
        # Skip slots that are already more than 10 minutes in the past
        if (now_ist - slot) > timedelta(minutes=10):
            continue

        wait_sec = (slot - now_ist).total_seconds()
        if wait_sec > 0:
            print(f"Sleeping {int(wait_sec)}s until {slot.strftime('%I:%M:%S %p IST')}...", flush=True)
            time.sleep(wait_sec)

        expected_candle_open = (slot - timedelta(minutes=15)).replace(second=0, microsecond=0)
        print(f"\n--- Checking candle closed at {slot.strftime('%I:%M %p IST')} ---", flush=True)

        # Retry up to 2 times (30s apart) if Yahoo Finance lags by a few seconds
        for attempt in range(3):
            batch_alerts = []
            all_fresh = True
            for name, cfg in SYMBOLS.items():
                try:
                    alerts, summary, snap = check_symbol(name, cfg, today_only=True)
                    print(f"[Try {attempt + 1}] {summary}", flush=True)
                    candle_ts = snap.get("candle_ts")
                    if not candle_ts or candle_ts < expected_candle_open:
                        all_fresh = False
                        continue
                    key = (name, candle_ts.isoformat())
                    if key not in alerted_keys:
                        alerted_keys.add(key)
                        batch_alerts.extend(alerts)
                except Exception as exc:
                    print(f"Error checking {name}: {exc}", flush=True)
                    all_fresh = False

            if batch_alerts:
                try:
                    send_telegram("\n\n".join(batch_alerts))
                    print(f"Sent {len(batch_alerts)} alert(s) to Telegram.", flush=True)
                except Exception as exc:
                    print(f"Failed sending Telegram alert: {exc}", flush=True)

            if all_fresh:
                break
            if attempt < 2:
                time.sleep(30)

    print(f"Finished {label}.", flush=True)


def main() -> None:
    if IS_MANUAL_TEST or SEND_SAMPLE:
        run_manual_once()
    else:
        run_live_session()


if __name__ == "__main__":
    main()
