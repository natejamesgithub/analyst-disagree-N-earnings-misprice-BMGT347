"""Measure market-adjusted returns over inclusive trading-session windows."""

import numpy as np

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
