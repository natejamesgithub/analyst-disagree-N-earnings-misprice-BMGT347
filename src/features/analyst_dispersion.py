"""Summarize the latest eligible EPS forecast per contributor."""

import numpy as np


def forecast_summary(forecasts, price, consensus_floor):
    """Return consensus, sample dispersion, coverage, and scaled dispersion.

    The caller supplies forecasts screened for timing, share basis, and unique
    broker–analyst pairs. With fewer than two forecasts, sample dispersion is missing.
    """
    consensus = forecasts.mean()
    std = forecasts.std(ddof=1)
    return {
        "consensus_eps": consensus,
        "forecast_std_eps": std,
        "analyst_count": int(forecasts.count()),
        "dispersion": std / abs(consensus)
        if abs(consensus) >= consensus_floor and consensus != 0
        else np.nan,
        "dispersion_price": std / price if np.isfinite(price) and price > 0 else np.nan,
    }
