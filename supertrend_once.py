"""
Supertrend flip alert (GitHub Actions version).
Runs ONCE each time GitHub starts it (about every 5 minutes), checks for a new
Supertrend flip, sends a phone notification via ntfy.sh, and exits.
"""

import json
import os
import sys
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import requests
import yfinance as yf

# ===================== SETTINGS (edit these) =====================
SYMBOL = "^NSEI"            # ^NSEI = Nifty 50, ^NSEBANK = Bank Nifty, RELIANCE.NS = stock
NAME = "Nifty 50"           # name shown in the notification
ST_PERIOD = 10              # Supertrend ATR period
ST_MULTIPLIER = 3.0         # Supertrend multiplier
USE_DMI_FILTER = False      # True = BUY only if +DI > -DI, SELL only if -DI > +DI
DMI_PERIOD = 14
USE_ADX_FILTER = True       # True = alert only if ADX is above ADX_MIN at the flip candle
ADX_MIN = 25                # the blue ADX line must be above this
CANDLE_MINUTES = 3
NTFY_TOPIC = os.environ.get("NTFY_TOPIC", "")   # set as a GitHub Secret, NOT written here
MARKET_OPEN = (9, 15)       # IST
MARKET_CLOSE = (15, 30)     # IST
# =================================================================

IST = "Asia/Kolkata"


def notify(title: str, message: str, tags: str = "chart_with_upwards_trend", priority: str = "urgent"):
    try:
        requests.post(
            f"https://ntfy.sh/{NTFY_TOPIC}",
            data=message.encode("utf-8"),
            headers={"Title": title, "Priority": priority, "Tags": tags},
            timeout=10,
        )
    except Exception as e:
        print("Notification failed:", e)


def rma(series: pd.Series, n: int) -> pd.Series:
    """Wilder's smoothing."""
    return series.ewm(alpha=1 / n, adjust=False).mean()


def supertrend(df: pd.DataFrame, period: int, mult: float) -> pd.Series:
    """Returns direction series: +1 = uptrend (green), -1 = downtrend (red)."""
    high, low, close = df["High"], df["Low"], df["Close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    atr = rma(tr, period)

    hl2 = (high + low) / 2
    upper_basic = (hl2 + mult * atr).to_numpy()
    lower_basic = (hl2 - mult * atr).to_numpy()
    c = close.to_numpy()

    n = len(df)
    upper = upper_basic.copy()
    lower = lower_basic.copy()
    direction = np.ones(n, dtype=int)

    for i in range(1, n):
        # final bands
        upper[i] = (
            upper_basic[i]
            if upper_basic[i] < upper[i - 1] or c[i - 1] > upper[i - 1]
            else upper[i - 1]
        )
        lower[i] = (
            lower_basic[i]
            if lower_basic[i] > lower[i - 1] or c[i - 1] < lower[i - 1]
            else lower[i - 1]
        )
        # direction
        if direction[i - 1] == -1 and c[i] > upper[i - 1]:
            direction[i] = 1
        elif direction[i - 1] == 1 and c[i] < lower[i - 1]:
            direction[i] = -1
        else:
            direction[i] = direction[i - 1]

    return pd.Series(direction, index=df.index)


def dmi(df: pd.DataFrame, n: int):
    high, low, close = df["High"], df["Low"], df["Close"]
    up = high.diff()
    down = -low.diff()
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    atr = rma(tr, n)
    plus_di = 100 * rma(pd.Series(plus_dm, index=df.index), n) / atr
    minus_di = 100 * rma(pd.Series(minus_dm, index=df.index), n) / atr
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di)
    adx = rma(dx, n)
    return plus_di, minus_di, adx


def get_candles() -> pd.DataFrame:
    """Fetch 1m data, resample to N-minute candles, drop the unfinished candle."""
    raw = yf.download(
        SYMBOL, period="5d", interval="1m", progress=False, auto_adjust=False
    )
    if raw is None or raw.empty:
        return pd.DataFrame()
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    raw.index = (
        raw.index.tz_convert(IST) if raw.index.tz else raw.index.tz_localize(IST)
    )
    df = (
        raw.resample(f"{CANDLE_MINUTES}min")
        .agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"})
        .dropna()
    )
    # keep only fully closed candles
    now = pd.Timestamp.now(tz=IST)
    df = df[df.index + timedelta(minutes=CANDLE_MINUTES) <= now]
    return df


def market_is_open() -> bool:
    now = datetime.now(tz=None)
    ist_now = pd.Timestamp.now(tz=IST)
    if ist_now.weekday() >= 5:
        return False
    open_t = ist_now.replace(hour=MARKET_OPEN[0], minute=MARKET_OPEN[1], second=0)
    close_t = ist_now.replace(hour=MARKET_CLOSE[0], minute=MARKET_CLOSE[1], second=0)
    return open_t <= ist_now <= close_t + timedelta(minutes=CANDLE_MINUTES)


STATE_FILE = "state.json"


def load_last_alerted():
    try:
        with open(STATE_FILE) as f:
            value = json.load(f).get("last_alerted")
        return pd.Timestamp(value) if value else None
    except Exception:
        return None


def save_last_alerted(ts):
    with open(STATE_FILE, "w") as f:
        json.dump({"last_alerted": ts.isoformat()}, f)


def manual_test():
    """Runs when you press 'Run workflow' by hand. Proves the phone alert AND the data feed work."""
    try:
        df = get_candles()
        if df.empty:
            status = "DATA FETCH FAILED (Yahoo returned nothing)"
        else:
            status = (
                f"Data OK. Last closed {CANDLE_MINUTES}m candle "
                f"{df.index[-1].strftime('%d %b %H:%M')}, close {df['Close'].iloc[-1]:.2f}"
            )
    except Exception as e:
        status = f"DATA FETCH FAILED: {e}"
    print(status)
    notify("Test alert", f"Phone alert works. {status}", "bell")


def main():
    if not NTFY_TOPIC:
        print("ERROR: the NTFY_TOPIC secret is not set in GitHub.")
        sys.exit(1)

    # Pressing "Run workflow" by hand = test alert. An outside timer sends mode "check" = normal run.
    if os.environ.get("GITHUB_EVENT_NAME") == "workflow_dispatch" and os.environ.get("RUN_MODE") != "check":
        manual_test()
        return

    if not market_is_open():
        print("Market closed.")
        return

    df = get_candles()
    if len(df) < ST_PERIOD + 5:
        print("Not enough data yet.")
        return

    df["dir"] = supertrend(df, ST_PERIOD, ST_MULTIPLIER)
    df["plus_di"], df["minus_di"], df["adx"] = dmi(df, DMI_PERIOD)

    now = pd.Timestamp.now(tz=IST)
    session_open = now.replace(hour=MARKET_OPEN[0], minute=MARKET_OPEN[1], second=0, microsecond=0)
    last_alerted = load_last_alerted()
    cutoff = last_alerted if last_alerted is not None else now - timedelta(minutes=30)
    cutoff = max(cutoff, session_open)

    changed = df["dir"].ne(df["dir"].shift(1))
    changed.iloc[0] = False
    flips = df[changed]
    flips = flips[flips.index > cutoff]

    for candle_time, row in flips.iterrows():
        signal = "BUY" if row["dir"] == 1 else "SELL"
        dmi_ok = (
            row["plus_di"] > row["minus_di"]
            if signal == "BUY"
            else row["minus_di"] > row["plus_di"]
        )
        adx_ok = row["adx"] > ADX_MIN
        if (not USE_DMI_FILTER or dmi_ok) and (not USE_ADX_FILTER or adx_ok):
            option = "BUY CALL (CE)" if signal == "BUY" else "BUY PUT (PE)"
            msg = (
                f"{NAME} {signal} signal -> {option} @ {row['Close']:.2f}\n"
                f"Candle: {candle_time.strftime('%H:%M')} | Sent: {now.strftime('%H:%M')} IST\n"
                f"+DI {row['plus_di']:.1f} / -DI {row['minus_di']:.1f} / ADX {row['adx']:.1f}"
            )
            print(msg.replace("\n", " | "))
            notify(
                f"{signal}: {NAME}",
                msg,
                "green_circle" if signal == "BUY" else "red_circle",
            )
        else:
            print(f"{signal} flip at {candle_time.strftime('%H:%M')} skipped by filter (ADX {row['adx']:.1f})")

    if len(flips):
        save_last_alerted(flips.index[-1])
    else:
        trend = "UP" if df["dir"].iloc[-1] == 1 else "DOWN"
        print(f"No new flip. Trend {trend}, ADX {df['adx'].iloc[-1]:.1f}, last candle {df.index[-1].strftime('%H:%M')}")


if __name__ == "__main__":
    main()
