"""
Opening Range Breakout (ORB) alert for Nifty - GitHub Actions version.

Idea: the first 15 minutes (9:15-9:30) set a high and a low. If a 3-minute candle
CLOSES clearly above the high -> chances of upside -> CALL idea.
If a 3-minute candle CLOSES clearly below the low -> chances of downside -> PUT idea.

Runs ONCE each time it is started, checks, sends a phone notification via ntfy.sh, exits.
"""

import json
import os
import sys
from datetime import timedelta

import pandas as pd
import requests
import yfinance as yf

# ===================== SETTINGS (edit these) =====================
SYMBOL = "^NSEI"            # ^NSEI = Nifty 50, ^NSEBANK = Bank Nifty
NAME = "Nifty 50"
CANDLE_MINUTES = 3          # a candle must CLOSE beyond the range to count
OR_START = "09:15"          # opening range starts (IST)
OR_END = "09:30"            # opening range ends; signals only after this time
BUFFER_POINTS = 5           # candle must close this many points beyond the range
LAST_ENTRY = "13:30"        # no new signals from candles starting after this time
MAX_ALERTS_PER_DAY = 2      # 1 call-side + 1 put-side at most
ALERT_ON_FAILURE = True     # warn when price closes back inside the range
MAX_ALERT_AGE_MINUTES = 15  # ignore signals older than this (e.g. after an outage)
MIN_RANGE_BARS = 10         # need at least this many 1-min bars in the opening range
MARKET_OPEN = (9, 15)       # IST
MARKET_CLOSE = (15, 30)     # IST
PLAN_REMINDER = "Plan: 2 lots | SL -50 | lot 1 sell at +70 to +100 | lot 2 trail in 10-pt steps"
NTFY_TOPIC = os.environ.get("NTFY_TOPIC", "")   # set as a GitHub Secret, NOT written here
# =================================================================

IST = "Asia/Kolkata"
STATE_FILE = "state.json"


def now_ist() -> pd.Timestamp:
    return pd.Timestamp.now(tz=IST)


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
    return df[df.index + timedelta(minutes=minutes) <= now_ist()]


def market_is_open() -> bool:
    t = now_ist()
    if t.weekday() >= 5:
        return False
    open_t = t.replace(hour=MARKET_OPEN[0], minute=MARKET_OPEN[1], second=0)
    close_t = t.replace(hour=MARKET_CLOSE[0], minute=MARKET_CLOSE[1], second=0)
    return open_t <= t <= close_t + timedelta(minutes=CANDLE_MINUTES)


def opening_range(raw: pd.DataFrame, day: str):
    """(low, high, number of bars) of the opening range on that day, or None if incomplete."""
    on_day = raw.index.strftime("%Y-%m-%d") == day
    hhmm = raw.index.strftime("%H:%M")
    window = raw[on_day & (hhmm >= OR_START) & (hhmm < OR_END)]
    if len(window) < MIN_RANGE_BARS:
        return None
    return float(window["Low"].min()), float(window["High"].max()), len(window)


def day_candles(candles: pd.DataFrame, day: str) -> pd.DataFrame:
    """Closed candles of that day that start at or after the end of the opening range."""
    on_day = candles.index.strftime("%Y-%m-%d") == day
    hhmm = candles.index.strftime("%H:%M")
    return candles[on_day & (hhmm >= OR_END)]


def first_breach(window: pd.DataFrame, side: str, orl: float, orh: float):
    if side == "up":
        hit = window[window["Close"] > orh + BUFFER_POINTS]
    else:
        hit = window[window["Close"] < orl - BUFFER_POINTS]
    return hit.index[0] if len(hit) else None


def minutes_since_close(candle_start: pd.Timestamp) -> float:
    return (now_ist() - (candle_start + timedelta(minutes=CANDLE_MINUTES))).total_seconds() / 60


def load_state(day: str) -> dict:
    try:
        with open(STATE_FILE) as f:
            state = json.load(f)
    except Exception:
        state = {}
    if state.get("date") != day:        # new day (or old file format) -> start fresh
        state = {"date": day}
    state.setdefault("up", {})
    state.setdefault("down", {})
    return state


def save_state(state: dict):
    with open(STATE_FILE, "w") as f:
        json.dump(state, f)


def send_signal(side, row, candle_start, orl, orh):
    width = orh - orl
    sent = now_ist().strftime("%H:%M")
    if side == "up":
        title = f"CALL idea: {NAME}"
        head = f"{NAME} closed ABOVE the opening range high"
        view = "Chances of upside from here -> BUY CALL (CE)"
        fail = f"Breakout fails if {NAME} closes back below {orh:.2f}"
        tag = "green_circle"
    else:
        title = f"PUT idea: {NAME}"
        head = f"{NAME} closed BELOW the opening range low"
        view = "Chances of downside from here -> BUY PUT (PE)"
        fail = f"Breakdown fails if {NAME} closes back above {orl:.2f}"
        tag = "red_circle"
    lines = [
        head,
        f"Index {row['Close']:.2f} | Range {orl:.2f} - {orh:.2f} ({width:.0f} pts)",
        f"Candle {candle_start.strftime('%H:%M')} | Sent {sent} IST",
        view,
        fail,
    ]
    if PLAN_REMINDER:
        lines.append(PLAN_REMINDER)
    msg = "\n".join(lines)
    print(msg.replace("\n", " | "))
    notify(title, msg, tag, priority="urgent")


def send_failure(side, row, candle_start, orl, orh):
    if side == "up":
        body = (f"{NAME} closed back INSIDE the range at {row['Close']:.2f} "
                f"(below {orh:.2f}). The upside idea is weaker now.")
    else:
        body = (f"{NAME} closed back INSIDE the range at {row['Close']:.2f} "
                f"(above {orl:.2f}). The downside idea is weaker now.")
    body += f"\nCandle {candle_start.strftime('%H:%M')} | Sent {now_ist().strftime('%H:%M')} IST"
    print(body.replace("\n", " | "))
    notify(f"Breakout failed: {NAME}", body, "warning", priority="high")


def manual_test():
    """Runs when you press 'Run workflow' by hand. Proves the phone alert AND the data feed work."""
    try:
        raw = get_raw()
        if raw.empty:
            status = "DATA FETCH FAILED (Yahoo returned nothing)"
        else:
            last_day = raw.index[-1].strftime("%Y-%m-%d")
            rng = opening_range(raw, last_day)
            rng_text = f"{rng[0]:.2f} - {rng[1]:.2f}" if rng else "incomplete"
            status = (
                f"Data OK. Last bar {raw.index[-1].strftime('%d %b %H:%M')}, "
                f"close {raw['Close'].iloc[-1]:.2f}. Opening range on {last_day}: {rng_text}"
            )
    except Exception as e:
        status = f"DATA FETCH FAILED: {e}"
    print(status)
    notify("Test alert", f"Phone alert works. {status}", "bell")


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

    day = now_ist().strftime("%Y-%m-%d")
    raw = get_raw()
    if raw.empty:
        print("No data from Yahoo.")
        return

    rng = opening_range(raw, day)
    if rng is None:
        print(f"Opening range not ready ({OR_START}-{OR_END}) or data incomplete.")
        return
    orl, orh, nbars = rng

    cdf = day_candles(build_candles(raw, CANDLE_MINUTES), day)
    if cdf.empty:
        print(f"Range {orl:.2f} - {orh:.2f}. Waiting for the first candle after {OR_END}.")
        return

    state = load_state(day)
    before = json.dumps(state, sort_keys=True)
    alerts_today = sum(1 for s in ("up", "down") if state[s].get("alerted"))
    window = cdf[cdf.index.strftime("%H:%M") <= LAST_ENTRY]

    for side in ("up", "down"):
        st = state[side]

        # 1) new breakout?
        if st.get("candle") is None:
            ct = first_breach(window, side, orl, orh)
            if ct is not None:
                st["candle"] = ct.isoformat()
                if minutes_since_close(ct) > MAX_ALERT_AGE_MINUTES:
                    print(f"{side.upper()} breakout at {ct.strftime('%H:%M')} is too old - ignored.")
                elif alerts_today >= MAX_ALERTS_PER_DAY:
                    print(f"{side.upper()} breakout at {ct.strftime('%H:%M')} - daily alert limit reached.")
                else:
                    send_signal(side, cdf.loc[ct], ct, orl, orh)
                    st["alerted"] = True
                    alerts_today += 1

        # 2) did a breakout that we alerted on fail?
        if ALERT_ON_FAILURE and st.get("alerted") and not st.get("failed_sent"):
            later = cdf[cdf.index > pd.Timestamp(st["candle"])]
            back = later[later["Close"] < orh] if side == "up" else later[later["Close"] > orl]
            if len(back):
                ct = back.index[0]
                if minutes_since_close(ct) <= MAX_ALERT_AGE_MINUTES:
                    send_failure(side, back.loc[ct], ct, orl, orh)
                st["failed_sent"] = True

    if json.dumps(state, sort_keys=True) != before:
        save_state(state)

    last = cdf.iloc[-1]
    print(f"Range {orl:.2f} - {orh:.2f} | last close {last['Close']:.2f} "
          f"({cdf.index[-1].strftime('%H:%M')}) | alerts today {alerts_today}")


if __name__ == "__main__":
    main()
