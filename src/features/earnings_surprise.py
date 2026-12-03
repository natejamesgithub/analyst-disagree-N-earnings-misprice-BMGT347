"""Measure earnings surprises using the event's pre-announcement share price."""

import numpy as np


def standardized_surprise(actual_eps, consensus_eps, price):
    """Scale the EPS forecast error by a positive price on the same share basis."""
    if price <= 0 or not np.isfinite(price):
        return np.nan
    return (actual_eps - consensus_eps) / price
