"""Shared loading, grouping and trimming rules for the analysis modules."""
import numpy as np
import pandas as pd
from ..features.abnormal_returns import WINDOWS

RETURNS = ["abret_0", *WINDOWS]
NUMERIC = [
    "sue", "abs_sue", "dispersion", "dispersion_price", "analyst_count",
    "market_cap_millions", "log_market_cap", "book_to_market", "momentum",
    "volatility", *RETURNS,
]
CONTROLS = ["log_market_cap", "book_to_market", "momentum", "volatility", "log_analyst_count"]
DISAGREEMENT_GROUPS = ["Low Disagreement", "Some Disagreement", "High Disagreement"]
WINDOW_LABELS = {
    "abret_0": "AR[0]",
    "car_m1_p1": "CAR[-1,+1]",
    "car_p2_p20": "CAR[+2,+20]",
    "car_p2_p60": "CAR[+2,+60]",
}


def load_panel(path):
    """Read an event panel and add the period keys and transforms the analyses share."""
    panel = pd.read_csv(path, dtype={"ticker": str, "gvkey": str})
    return prepare(panel)


def prepare(panel):
    """Validate the event-panel schema and coerce analysis columns to floats."""
    required = ["permno", "announcement_date", *NUMERIC]
    missing = sorted(set(required).difference(panel.columns))
    if missing:
        raise ValueError(f"Event panel is missing columns: {', '.join(missing)}")
    panel = panel.copy()
    dates = pd.to_datetime(panel["announcement_date"], format="%Y-%m-%d")
    if dates.isna().any():
        raise ValueError("Every event must have an announcement date.")
    panel["announcement_date"] = dates
    panel["year"] = dates.dt.year
    panel["quarter"] = dates.dt.to_period("Q").astype(str)
    panel[NUMERIC] = panel[NUMERIC].apply(pd.to_numeric).astype(float)
    panel[NUMERIC] = panel[NUMERIC].replace([np.inf, -np.inf], np.nan)
    count = panel["analyst_count"]
    panel["log_analyst_count"] = np.log(count.where(count > 0))
    return panel


def winsorize(series, lower=0.01, upper=0.99):
    """Clip a series at pooled quantiles; missing values stay missing."""
    if lower <= 0 and upper >= 1:
        return series
    low, high = series.quantile([lower, upper])
    return series.clip(low, high)


def quantile_groups(values, bins, by=None, labels=None):
    """Assign 1..bins quantile groups, optionally within each ``by`` period."""
    def assign(column):
        n = column.count()
        if n < bins:
            return pd.Series(np.nan, index=column.index)
        percentile = (column.rank(method="average") - 0.5) / n
        return np.floor(percentile * bins).clip(0, bins - 1) + 1

    groups = values.groupby(by, group_keys=False).apply(assign) if by is not None else assign(values)
    groups = groups.reindex(values.index)
    if labels is None:
        return groups
    if len(labels) != bins:
        raise ValueError("Provide one label per group")
    return pd.Series(pd.Categorical(
        groups.map(dict(enumerate(labels, start=1))), categories=labels, ordered=True,
    ), index=values.index)


def mean_test(values):
    """Return n, mean, standard error and t-statistic of a sample mean."""
    values = pd.Series(values, dtype=float).dropna()
    n = len(values)
    mean = values.mean() if n else np.nan
    se = values.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
    t = mean / se if n > 1 and se > 0 else np.nan
    return {"n": n, "mean": mean, "se": se, "t": t}