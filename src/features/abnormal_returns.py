"""Measure market-adjusted returns over inclusive trading-session windows."""
import numpy as np
import pandas as pd

PATH_DAYS = (-1, 60)

WINDOWS = {
    "car_m1_p1": (-1, 1),
    "car_p2_p20": (2, 20),
    "car_p2_p60": (2, 60),
}


def returns_window(stock, market, left, right):
    """Align stock total returns to every session in a complete market window."""
    if left < 0 or right >= len(market) or left > right:
        return None
    sessions = market.index[left:right + 1]
    values = stock["total_return"].reindex(sessions).to_numpy(dtype=float, na_value=np.nan)
    return values if np.isfinite(values).all() else None


def abnormal(stock, market, left, right):
    """Sum stock minus market returns, or return NaN for an incomplete window."""
    returns = returns_window(stock, market, left, right)
    if returns is None:
        return np.nan
    benchmark = market["vwretd"].iloc[left:right + 1].to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(benchmark).all():
        return np.nan
    return float((returns - benchmark).sum())


def event_paths(events, daily, market, first=PATH_DAYS[0], last=PATH_DAYS[1]):
    """Return one row per event and relative session with its daily abnormal return."""
    columns = ["permno", "pends", "day", "date", "abret"]
    if events.empty:
        return pd.DataFrame(columns=columns)
    market = market.sort_values("date").reset_index(drop=True)
    calendar = market["date"].to_numpy()
    position = np.searchsorted(calendar, events["event_date"].to_numpy())
    on_calendar = (position < len(calendar)) & (
        calendar[np.minimum(position, len(calendar) - 1)] == events["event_date"].to_numpy()
    )
    if not on_calendar.all():
        raise ValueError("Every event_date must be a market session")

    days = np.arange(first, last + 1)
    session = np.repeat(position, len(days)) + np.tile(days, len(events))
    frame = pd.DataFrame({
        "permno": np.repeat(events["permno"].to_numpy(), len(days)),
        "pends": np.repeat(events["pends"].to_numpy(), len(days)),
        "day": np.tile(days, len(events)),
        "session": session,
    })
    frame = frame[frame["session"].between(0, len(calendar) - 1)]
    frame["date"] = calendar[frame["session"]]
    frame["vwretd"] = market["vwretd"].to_numpy()[frame["session"]]
    stock = daily[["permno", "date", "total_return"]]
    frame = frame.merge(stock, on=["permno", "date"], how="inner")
    frame["abret"] = frame["total_return"] - frame["vwretd"]
    frame = frame[np.isfinite(frame["abret"])]
    return frame.sort_values(["permno", "pends", "day"])[columns].reset_index(drop=True)