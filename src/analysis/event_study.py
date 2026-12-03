"""Compare announcement and drift abnormal returns across event characteristics."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
from ..data.storage import publish
from ..features.abnormal_returns import PATH_DAYS
from .panel import DISAGREEMENT_GROUPS, RETURNS, load_panel, mean_test, quantile_groups

TERCILES = ["Low", "Middle", "High"]
SURPRISE_SIGNS = ["Negative", "Zero", "Positive"]


def clustered_mean(values, clusters):
    """Mean with a standard error clustered by ``clusters`` (needs two or more clusters)."""
    observed = values.notna()
    values, clusters = values[observed], clusters[observed]
    basic = mean_test(values)
    if clusters.nunique() < 2:
        return {**basic, "se_cluster": np.nan, "t_cluster": np.nan}
    fit = sm.OLS(values.to_numpy(), np.ones((len(values), 1))).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(clusters)[0]},
    )
    se = float(fit.bse[0])
    return {**basic, "se_cluster": se, "t_cluster": basic["mean"] / se if se > 0 else np.nan}


def add_groups(panel):
    """Attach the event-study groupings used throughout the analysis."""
    panel = panel.copy()
    by = panel["quarter"]
    panel["surprise_sign"] = pd.Categorical(
        np.sign(panel["sue"]).map(dict(zip([-1, 0, 1], SURPRISE_SIGNS))),
        categories=SURPRISE_SIGNS, ordered=True,
    )
    panel["surprise_quintile"] = quantile_groups(
        panel["sue"], 5, by, [f"SUE Q{i}" for i in range(1, 6)],
    )
    panel["disagreement_group"] = quantile_groups(panel["dispersion"], 3, by, DISAGREEMENT_GROUPS)
    panel["coverage_group"] = quantile_groups(panel["analyst_count"], 3, by, TERCILES)
    panel["size_group"] = quantile_groups(panel["log_market_cap"], 3, by, TERCILES)
    return panel


GROUPINGS = {
    "all": None,
    "surprise_sign": "surprise_sign",
    "surprise_quintile": "surprise_quintile",
    "disagreement_group": "disagreement_group",
    "coverage_group": "coverage_group",
    "size_group": "size_group",
}


def window_means(panel):
    """Mean abnormal return for every window within every grouping."""
    rows = []
    for name, column in GROUPINGS.items():
        groups = [("All events", panel)] if column is None else [
            (str(level), frame) for level, frame in panel.groupby(column, observed=False)
        ]
        for level, frame in groups:
            for window in RETURNS:
                rows.append({
                    "grouping": name, "group": level, "window": window,
                    **clustered_mean(frame[window], frame["quarter"]),
                })
    return pd.DataFrame(rows)


def high_minus_low(panel):
    """High-minus-low differences for each grouping, with Welch t-statistics."""
    pairs = {
        "surprise_quintile": ("SUE Q5", "SUE Q1"),
        "disagreement_group": ("High Disagreement", "Low Disagreement"),
        "coverage_group": ("High", "Low"),
        "size_group": ("High", "Low"),
        "surprise_sign": ("Positive", "Negative"),
    }
    rows = []
    for grouping, (high, low) in pairs.items():
        for window in RETURNS:
            a = panel.loc[panel[grouping] == high, window].dropna()
            b = panel.loc[panel[grouping] == low, window].dropna()
            difference = a.mean() - b.mean()
            se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)) if min(len(a), len(b)) > 1 else np.nan
            rows.append({
                "grouping": grouping, "high": high, "low": low, "window": window,
                "n_high": len(a), "n_low": len(b), "difference": difference, "se": se,
                "t": difference / se if se and se > 0 else np.nan,
            })
    return pd.DataFrame(rows)


def cumulative_paths(panel, paths, first=PATH_DAYS[0], last=PATH_DAYS[1]):
    """Mean daily AR and CAR by event day, overall and by surprise sign * disagreement."""
    length = last - first + 1
    paths = paths[paths["day"].between(first, last)]
    complete = paths.groupby(["permno", "pends"])["day"].transform("size").eq(length)
    paths = paths[complete].sort_values(["permno", "pends", "day"]).copy()
    paths["car"] = paths.groupby(["permno", "pends"])["abret"].cumsum()
    keys = panel[["permno", "pends", "surprise_sign", "disagreement_group"]]
    paths = paths.merge(keys, on=["permno", "pends"], how="inner")

    def summarize(frame, surprise, disagreement):
        out = frame.groupby("day").agg(
            events=("abret", "size"), ar_mean=("abret", "mean"),
            car_mean=("car", "mean"), car_sd=("car", "std"),
        ).reset_index()
        out["car_se"] = out["car_sd"] / np.sqrt(out["events"])
        out.insert(0, "disagreement_group", disagreement)
        out.insert(0, "surprise_sign", surprise)
        return out.drop(columns="car_sd")

    tables = [summarize(paths, "All", "All")]
    for (surprise, disagreement), frame in paths.groupby(
        ["surprise_sign", "disagreement_group"], observed=True,
    ):
        tables.append(summarize(frame, str(surprise), str(disagreement)))
    for surprise, frame in paths.groupby("surprise_sign", observed=True):
        tables.append(summarize(frame, str(surprise), "All"))
    return pd.concat(tables, ignore_index=True)


def run(panel, paths=None):
    panel = add_groups(panel)
    tables = {
        "window_means": window_means(panel),
        "high_minus_low": high_minus_low(panel),
    }
    if paths is not None:
        tables["cumulative_paths"] = cumulative_paths(panel, paths)
    return tables


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--input", type=Path, required=True, help="Pipeline event_panel.csv")
    cli.add_argument("--paths", type=Path, help="Pipeline event_abnormal_returns.csv, for CAR curves")
    cli.add_argument("--output-dir", type=Path, required=True, help="A new directory for the tables")
    args = cli.parse_args()
    try:
        panel = load_panel(args.input)
        paths = pd.read_csv(args.paths) if args.paths else None
        publish(args.output_dir, run(panel, paths))
    except (OSError, ValueError) as exc:
        cli.exit(2, f"error: {exc}\n")
    print(f"Wrote event-study tables for {len(panel)} events to {args.output_dir}")


if __name__ == "__main__":
    main()