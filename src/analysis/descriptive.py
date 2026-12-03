"""Summarize coverage, earnings signals, and returns in an event panel."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ..data.storage import publish
from ..features.abnormal_returns import WINDOWS

RETURNS = ["abret_0", *WINDOWS]
VARIABLES = [
    "sue", "abs_sue", "dispersion", "dispersion_price", "analyst_count",
    "market_cap_millions", "log_market_cap", "book_to_market", "momentum",
    "volatility", *RETURNS,
]
DISAGREEMENT_GROUPS = ["Low Disagreement", "Some Disagreement", "High Disagreement"]
SURPRISE_GROUPS = ["Negative", "Neutral", "Positive"]


def disagreement_groups(dispersion):
    """Form pooled thirds using midpoint ranks, keeping identical values together."""
    ranks = dispersion.rank(method="average")
    percentiles = (ranks - 0.5) / dispersion.count()
    return pd.cut(
        percentiles, [-np.inf, 1 / 3, 2 / 3, np.inf],
        labels=DISAGREEMENT_GROUPS,
    )


def group_statistics(panel, keys):
    """Aggregate each variable over the events where it is observed."""
    grouped = panel.groupby(keys, observed=False, dropna=True)
    statistics = {"events": ("sue", "size")}
    for variable in ["sue", "dispersion", "analyst_count", *RETURNS]:
        statistics[f"{variable}_n"] = (variable, "count")
        statistics[f"{variable}_mean"] = (variable, "mean")
    return grouped.agg(**statistics).reset_index()


def summarize(panel):
    """Build analysis tables from the data pipeline's event-panel schema."""
    required = ["announcement_date", *VARIABLES]
    missing = sorted(set(required).difference(panel.columns))
    if missing:
        raise ValueError(f"Event panel is missing columns: {', '.join(missing)}")
    panel = panel[required].copy()
    dates = pd.to_datetime(panel["announcement_date"], format="%Y-%m-%d")
    if dates.isna().any():
        raise ValueError("Every event must have an announcement date.")
    panel["year"] = dates.dt.year
    panel[VARIABLES] = panel[VARIABLES].apply(pd.to_numeric).astype(float)
    panel[VARIABLES] = panel[VARIABLES].replace([np.inf, -np.inf], np.nan)

    values = panel[VARIABLES]
    summary = values.describe(percentiles=[0.01, 0.25, 0.5, 0.75, 0.99]).T
    summary = summary.rename(columns={"count": "n"})
    summary["n"] = summary["n"].astype(int)
    summary.insert(1, "missing", len(panel) - summary["n"])

    observed = values.notna().astype("int64")
    pair_counts = observed.T.dot(observed)
    correlations = values.corr(method="pearson", min_periods=2)

    annual = panel.groupby("year").agg(
        events=("sue", "size"),
        sue_n=("sue", "count"),
        dispersion_n=("dispersion", "count"),
        analyst_count_mean=("analyst_count", "mean"),
        analyst_count_median=("analyst_count", "median"),
    ).reset_index()

    panel["disagreement_group"] = disagreement_groups(panel["dispersion"])
    panel["surprise_group"] = pd.Categorical(
        np.sign(panel["sue"]).map(dict(zip([-1, 0, 1], SURPRISE_GROUPS))),
        categories=SURPRISE_GROUPS, ordered=True,
    )
    grouped = group_statistics(panel, "disagreement_group")
    bounds = panel.groupby("disagreement_group", observed=False)["dispersion"].agg(
        dispersion_min="min", dispersion_max="max",
    ).reset_index()
    two_way = group_statistics(panel, ["surprise_group", "disagreement_group"])
    coverage = pd.DataFrame([{
        "events": len(panel),
        "missing_sue": int(panel["sue"].isna().sum()),
        "missing_dispersion": int(panel["dispersion"].isna().sum()),
        "missing_sue_or_dispersion": int(panel[["sue", "dispersion"]].isna().any(axis=1).sum()),
    }])
    return {
        "summary_statistics": summary.rename_axis("variable").reset_index(),
        "correlations": correlations.rename_axis("variable").reset_index(),
        "correlation_counts": pair_counts.rename_axis("variable").reset_index(),
        "annual_coverage": annual,
        "disagreement_groups": grouped.merge(bounds, on="disagreement_group"),
        "surprise_by_disagreement": two_way,
        "sample_coverage": coverage,
    }


def main():
    cli = argparse.ArgumentParser(
        description=__doc__,
        epilog=(
            "Disagreement groups use pooled midpoint ranks. Ties stay together, "
            "so group sizes can differ. Surprise groups use the sign of SUE, with "
            "exactly zero as Neutral. Return means use available observations and "
            "are reported as decimals."
        ),
    )
    cli.add_argument("--input", type=Path, required=True, help="Pipeline event_panel.csv")
    cli.add_argument("--output-dir", type=Path, required=True, help="A new directory for the tables")
    args = cli.parse_args()
    try:
        panel = pd.read_csv(args.input, usecols=lambda name: name in ["announcement_date", *VARIABLES])
        publish(args.output_dir, summarize(panel))
    except (OSError, ValueError) as exc:
        cli.exit(2, f"error: {exc}\n")
    print(f"Wrote descriptive tables for {len(panel)} events to {args.output_dir}")


if __name__ == "__main__":
    main()
