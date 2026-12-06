"""
Supertrend flip alert (GitHub Actions version, with filters).
Runs ONCE each time it is started, checks for a new Supertrend flip,
applies the filters below, sends a phone notification via ntfy.sh, and exits.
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
SYMBOL = "^NSEI"            # ^NSEI = Nifty 50, ^NSEBANK = Bank Nifty
NAME = "Nifty 50"
ST_PERIOD = 10              # Supertrend ATR period
ST_MULTIPLIER = 3.0         # Supertrend multiplier
DMI_PERIOD = 14             # ADX / DI period
CANDLE_MINUTES = 3
MARKET_OPEN = (9, 15)       # IST
MARKET_CLOSE = (15, 30)     # IST
NTFY_TOPIC = os.environ.get("NTFY_TOPIC", "")   # set as a GitHub Secret, NOT written here

# ---------- FILTERS: True = on, False = off ----------
# 1. Direction check: BUY only if +DI > -DI, SELL only if -DI > +DI
USE_DMI_FILTER = True

# 2. ADX strength: ADX must be above ADX_MIN, and (optionally) rising
USE_ADX_FILTER = True
ADX_MIN = 20                # you can set this back to 25
USE_ADX_RISING = True
ADX_RISING_CANDLES = 3      # ADX must be higher than it was this many candles ago

# 3. Skip late/stretched entries: price already moved too far past the level it broke
USE_STRETCH_FILTER = False
MAX_STRETCH_ATR = 1.0       # in ATRs (roughly "average candle sizes")

# 4. Bigger-timeframe agreement: the 15m Supertrend must point the same way
USE_HTF_FILTER = False
HTF_MINUTES = 15

# 5. Skip noisy times (candle start time, IST)
USE_TIME_FILTER = False
NO_TRADE_WINDOWS = [("09:15", "09:30"), ("11:30", "13:30")]

# DI and ADX-rising lag behind the flip, so they often fail on the flip candle itself.
# Allow the filters to pass up to this many candles AFTER the flip (as long as the
# Supertrend has not flipped back). 0 = only the flip candle counts.
CONFIRM_CANDLES = 2
# =================================================================

IST = "Asia/Kolkata"
STATE_FILE = "state.json"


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


def supertrend(df: pd.DataFrame, period: int, mult: float):
    """Returns (direction, upper band, lower band, ATR). direction: +1 = up, -1 = down."""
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
        if direction[i - 1] == -1 and c[i] > upper[i - 1]:
            direction[i] = 1
        elif direction[i - 1] == 1 and c[i] < lower[i - 1]:
            direction[i] = -1
        else:
            direction[i] = direction[i - 1]

    return (
        pd.Series(direction, index=df.index),
        pd.Series(upper, index=df.index),
        pd.Series(lower, index=df.index),
        atr,
    )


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


def get_raw() -> pd.DataFrame:
    """Download 1-minute data (last 5 days) and put it on Indian time."""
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
    return raw


def build_candles(raw: pd.DataFrame, minutes: int) -> pd.DataFrame:
    """Resample 1m data to N-minute candles and drop the unfinished one."""
    df = (
        raw.resample(f"{minutes}min")
        .agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"})
        .dropna()
    )
    now = pd.Timestamp.now(tz=IST)
    return df[df.index + timedelta(minutes=minutes) <= now]


def get_candles() -> pd.DataFrame:
    raw = get_raw()
    if raw.empty:
        return pd.DataFrame()
    return build_candles(raw, CANDLE_MINUTES)


def market_is_open() -> bool:
    ist_now = pd.Timestamp.now(tz=IST)
    if ist_now.weekday() >= 5:
        return False
    open_t = ist_now.replace(hour=MARKET_OPEN[0], minute=MARKET_OPEN[1], second=0)
    close_t = ist_now.replace(hour=MARKET_CLOSE[0], minute=MARKET_CLOSE[1], second=0)
    return open_t <= ist_now <= close_t + timedelta(minutes=CANDLE_MINUTES)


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


def evaluate(df, i, j, htf):
    """Why the signal from flip candle i fails the filters when checked on candle j.
    Returns a list of reasons; an empty list means it passes."""
    row = df.iloc[j]
    is_buy = df["dir"].iloc[i] == 1
    reasons = []

    if USE_DMI_FILTER:
        ok = row["plus_di"] > row["minus_di"] if is_buy else row["minus_di"] > row["plus_di"]
        if not ok:
            reasons.append("DI against signal")

    if USE_ADX_FILTER and not row["adx"] > ADX_MIN:
        reasons.append(f"ADX {row['adx']:.1f} not above {ADX_MIN}")

    if USE_ADX_RISING and j >= ADX_RISING_CANDLES:
        if not row["adx"] > df["adx"].iloc[j - ADX_RISING_CANDLES]:
            reasons.append("ADX not rising")

    if USE_STRETCH_FILTER:
        broken = df["broken"].iloc[i]
        move = (row["Close"] - broken) if is_buy else (broken - row["Close"])
        stretch = move / row["atr"]
        if stretch > MAX_STRETCH_ATR:
            reasons.append(f"stretched {stretch:.1f} ATR")

    if USE_HTF_FILTER:
        end = df.index[j] + timedelta(minutes=CANDLE_MINUTES)
        closed = htf[htf.index + timedelta(minutes=HTF_MINUTES) <= end]
        if closed.empty or (closed["dir"].iloc[-1] == 1) != is_buy:
            reasons.append(f"{HTF_MINUTES}m trend disagrees")

    if USE_TIME_FILTER:
        t = df.index[j].strftime("%H:%M")
        for start, stop in NO_TRADE_WINDOWS:
            if start <= t < stop:
                reasons.append(f"no-trade time {start}-{stop}")

    return reasons


def main():
    if not NTFY_TOPIC:
        print("ERROR: the NTFY_TOPIC secret is not set in GitHub.")
        sys.exit(1)

    # "Run workflow" by hand = test alert. The outside timer sends mode "check" = normal run.
    if os.environ.get("GITHUB_EVENT_NAME") == "workflow_dispatch" and os.environ.get("RUN_MODE") != "check":
        manual_test()
        return

    if not market_is_open():
        print("Market closed.")
        return

    raw = get_raw()
    if raw.empty:
        print("No data from Yahoo.")
        return
    df = build_candles(raw, CANDLE_MINUTES)
    if len(df) < ST_PERIOD + 5:
        print("Not enough data yet.")
        return

    df["dir"], df["upper"], df["lower"], df["atr"] = supertrend(df, ST_PERIOD, ST_MULTIPLIER)
    df["plus_di"], df["minus_di"], df["adx"] = dmi(df, DMI_PERIOD)
    # the band the price just broke through on a flip candle
    df["broken"] = np.where(df["dir"] == 1, df["upper"].shift(1), df["lower"].shift(1))

    htf = None
    if USE_HTF_FILTER:
        htf = build_candles(raw, HTF_MINUTES)
        htf["dir"] = supertrend(htf, ST_PERIOD, ST_MULTIPLIER)[0]

    now = pd.Timestamp.now(tz=IST)
    session_open = now.replace(hour=MARKET_OPEN[0], minute=MARKET_OPEN[1], second=0, microsecond=0)
    last_alerted = load_last_alerted()
    cutoff = last_alerted if last_alerted is not None else now - timedelta(minutes=30)
    cutoff = max(cutoff, session_open)

    changed = df["dir"].ne(df["dir"].shift(1))
    changed.iloc[0] = False
    last_i = len(df) - 1
    flips = [p for p in range(len(df)) if changed.iloc[p] and df.index[p] > cutoff]

    newest_resolved = None
    for i in flips:
        signal = "BUY" if df["dir"].iloc[i] == 1 else "SELL"
        flip_time = df.index[i].strftime("%H:%M")
        resolved = False
        last_reasons = []
        for k in range(CONFIRM_CANDLES + 1):
            j = i + k
            if j > last_i:
                break                                   # waiting for more candles
            if df["dir"].iloc[j] != df["dir"].iloc[i]:
                print(f"{signal} flip at {flip_time} reversed before it passed the filters.")
                resolved = True
                break
            last_reasons = evaluate(df, i, j, htf)
            if not last_reasons:
                row = df.iloc[j]
                option = "BUY CALL (CE)" if signal == "BUY" else "BUY PUT (PE)"
                confirmed = f", confirmed {df.index[j].strftime('%H:%M')}" if k else ""
                msg = (
                    f"{NAME} {signal} signal -> {option} @ {row['Close']:.2f}\n"
                    f"Flip candle {flip_time}{confirmed} | Sent {now.strftime('%H:%M')} IST\n"
                    f"+DI {row['plus_di']:.1f} / -DI {row['minus_di']:.1f} / ADX {row['adx']:.1f}"
                )
                print(msg.replace("\n", " | "))
                notify(
                    f"{signal}: {NAME}",
                    msg,
                    "green_circle" if signal == "BUY" else "red_circle",
                )
                resolved = True
                break
        else:
            print(f"{signal} flip at {flip_time} skipped: {', '.join(last_reasons)}")
            resolved = True

        if resolved:
            newest_resolved = df.index[i]
        else:
            print(f"{signal} flip at {flip_time} waiting for confirmation ({', '.join(last_reasons)})")

    if newest_resolved is not None:
        save_last_alerted(newest_resolved)
    if not flips:
        trend = "UP" if df["dir"].iloc[-1] == 1 else "DOWN"
        print(f"No new flip. Trend {trend}, ADX {df['adx'].iloc[-1]:.1f}, last candle {df.index[-1].strftime('%H:%M')}")


if __name__ == "__main__":
    main()
