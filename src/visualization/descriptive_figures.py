"""Create six descriptive research figures from a completed event panel."""

import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np
import pandas as pd

from ..analysis.descriptive import (
    DISAGREEMENT_GROUPS, SURPRISE_GROUPS, disagreement_groups,
)

COLORS = ["#2563EB", "#D97706", "#047857"]
WINDOWS = {
    "car_m1_p1": "Announcement CAR [−1, +1]",
    "car_p2_p20": "Post-announcement CAR [+2, +20]",
    "car_p2_p60": "Post-announcement CAR [+2, +60]",
}
REQUIRED = ["announcement_date", "sue", "dispersion", "analyst_count", *WINDOWS]


def prepare(panel):
    missing = sorted(set(REQUIRED) - set(panel))
    if missing:
        raise ValueError(f"Missing event-panel columns: {missing}")
    frame = panel[REQUIRED].copy()
    if frame.empty:
        raise ValueError("The event panel contains no events.")
    dates = pd.to_datetime(frame["announcement_date"], format="%Y-%m-%d", errors="raise")
    if dates.isna().any():
        raise ValueError("Every event must have an announcement date.")
    frame["year"] = dates.dt.year
    numeric = REQUIRED[1:]
    frame[numeric] = frame[numeric].apply(pd.to_numeric, errors="raise").astype(float)
    frame[numeric] = frame[numeric].replace([np.inf, -np.inf], np.nan)
    frame["disagreement_group"] = disagreement_groups(frame["dispersion"])
    frame["surprise_group"] = pd.Categorical(
        np.sign(frame["sue"]).map({-1: "Negative", 0: "Neutral", 1: "Positive"}),
        categories=SURPRISE_GROUPS, ordered=True,
    )
    return frame


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11,
        "axes.titleweight": "bold", "axes.labelcolor": "#334155",
        "axes.edgecolor": "#CBD5E1", "text.color": "#0F172A",
        "xtick.color": "#475569", "ytick.color": "#475569",
        "axes.spines.top": False, "axes.spines.right": False,
        "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.facecolor": "white",
    })


def finish(fig, output, name, title, subtitle, footnote, right=0.96):
    fig.suptitle(title, x=0.08, y=0.965, ha="left", fontsize=20, fontweight="bold")
    fig.text(0.08, 0.90, subtitle, ha="left", fontsize=10, color="#64748B")
    fig.text(0.08, 0.035, footnote, ha="left", fontsize=9, color="#64748B")
    fig.subplots_adjust(left=0.09, right=right, top=0.80, bottom=0.18)
    fig.savefig(output / f"{name}.png", dpi=220)
    fig.savefig(output / f"{name}.pdf")
    plt.close(fig)


def histogram(frame, output, column, name, title, xlabel, lower, upper, multiplier=1):
    values = frame[column].dropna()
    if values.empty:
        raise ValueError(f"No observed values for {column}.")
    bounds = values.quantile([lower, upper]).to_numpy()
    shown = values[values.between(*bounds)] * multiplier
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.hist(shown, bins=65, color=COLORS[0], edgecolor="white", linewidth=0.35)
    if column == "sue":
        ax.axvline(0, color="#BE123C", linewidth=1.4, linestyle="--")
    ax.set(xlabel=xlabel, ylabel="Earnings events")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
    ax.grid(axis="y", alpha=0.15)
    ax.set_axisbelow(True)
    finish(
        fig, output, name, title,
        f"{len(shown):,} displayed events · {len(values):,} observed values",
        f"Display range uses empirical percentiles {lower * 100:g}–{upper * 100:g}. "
        "Observations outside this range are omitted from this chart only.",
    )
    return {"observed": len(values), "displayed": len(shown), "display_bounds_raw": bounds.tolist()}


def create(panel, output):
    style()
    frame = prepare(panel)
    years = range(int(frame["year"].min()), int(frame["year"].max()) + 1)
    span = f"{min(years)}–{max(years)}"
    metadata = {"events": len(frame), "years": [min(years), max(years)]}

    fig, ax = plt.subplots(figsize=(11, 6))
    counts = frame.groupby("year").size().reindex(years, fill_value=0)
    ax.bar(counts.index, counts, color=COLORS[0], width=0.72)
    ax.set(xlabel="Announcement year", ylabel="Retained earnings events")
    ax.set_xticks(list(years)[::2])
    ax.set_xlim(min(years) - 0.7, max(years) + 0.7)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
    ax.grid(axis="y", alpha=0.15)
    ax.set_axisbelow(True)
    finish(fig, output, "01_annual_coverage", "Research sample across time",
           f"{len(frame):,} retained earnings events · {span}",
           "Counts reflect the pipeline's security, identifier, forecast and timing filters.")

    metadata["dispersion_display"] = histogram(
        frame, output, "dispersion", "02_analyst_disagreement",
        "How much do analysts disagree?", "Forecast standard deviation / absolute consensus EPS",
        0, 0.99,
    )
    metadata["surprise_display"] = histogram(
        frame, output, "sue", "03_earnings_surprises",
        "Earnings surprises relative to share price", "(Actual EPS − consensus EPS) / price (%)",
        0.01, 0.99, multiplier=100,
    )

    grouped = frame.groupby(["surprise_group", "disagreement_group"], observed=False)
    means = grouped[list(WINDOWS)].mean() * 10_000
    ns = grouped[list(WINDOWS)].count()
    finite = means.to_numpy()[np.isfinite(means.to_numpy())]
    limit = max(float(np.abs(finite).max()) if len(finite) else 0, 1)
    fig, axes = plt.subplots(1, 3, figsize=(15, 6))
    image = None
    for ax, (column, label) in zip(axes, WINDOWS.items()):
        matrix = means[column].unstack("disagreement_group").reindex(
            index=SURPRISE_GROUPS, columns=DISAGREEMENT_GROUPS,
        )
        counts = ns[column].unstack("disagreement_group").reindex_like(matrix)
        image = ax.imshow(np.ma.masked_invalid(matrix.to_numpy()), cmap="RdBu",
                          vmin=-limit, vmax=limit, aspect="auto")
        ax.set_title(label, fontsize=11, pad=12)
        ax.set_xticks(range(3), ["Low", "Some", "High"])
        ax.set_yticks(range(3), SURPRISE_GROUPS)
        ax.set_xlabel("Analyst disagreement")
        for row in range(3):
            for col in range(3):
                value = matrix.iloc[row, col]
                n = counts.iloc[row, col]
                label = f"{value:+.0f} bp\nn={n:,.0f}" if pd.notna(value) else "No data"
                color = "white" if pd.notna(value) and abs(value) > limit * 0.55 else "#0F172A"
                ax.text(col, row, label, ha="center", va="center", fontsize=10, color=color)
        ax.spines[["left", "bottom"]].set_visible(False)
    axes[0].set_ylabel("Earnings-surprise sign")
    color_ax = fig.add_axes([0.925, 0.24, 0.01, 0.49])
    fig.colorbar(image, cax=color_ax, label="Basis points")
    finish(fig, output, "04_surprise_disagreement_returns", "Market reaction and subsequent drift",
           "Mean market-adjusted cumulative return · shared color scale · 100 basis points = 1%",
           "Pooled disagreement thirds keep ties together. Neutral means exactly zero surprise. "
           "Each cell uses events with an observed CAR.", right=0.88,
    )

    observed = frame[frame["sue"].notna()].copy()
    if observed.empty:
        raise ValueError("No observed earnings surprises.")
    bin_count = min(10, observed["sue"].nunique())
    if bin_count == 1:
        observed["surprise_bin"] = 0
    else:
        observed["surprise_bin"] = pd.qcut(observed["sue"], q=bin_count, labels=False, duplicates="drop")
    interactions = observed.groupby(["surprise_bin", "disagreement_group"], observed=True)
    interaction_means = interactions[["car_p2_p20", "car_p2_p60"]].mean() * 10_000
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), sharey=True)
    for ax, column in zip(axes, ("car_p2_p20", "car_p2_p60")):
        for group, color in zip(DISAGREEMENT_GROUPS, COLORS):
            if group not in interaction_means.index.get_level_values("disagreement_group"):
                continue
            values = interaction_means.xs(group, level="disagreement_group")[column].sort_index()
            ax.plot(values.index + 1, values, marker="o", markersize=4, linewidth=2,
                    label=group, color=color)
        ax.axhline(0, color="#94A3B8", linewidth=0.9)
        ax.set(xlabel="Earnings-surprise quantile (lowest → highest)", title=WINDOWS[column])
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(alpha=0.15)
    axes[0].set_ylabel("Mean market-adjusted CAR (basis points)")
    axes[1].legend(frameon=False, fontsize=9, loc="best")
    finish(fig, output, "05_surprise_drift_by_disagreement", "Does disagreement change the drift pattern?",
           f"Descriptive event means across pooled surprise quantiles · {span}",
           "Quantile boundaries use all observed surprises. Ties may reduce the number of bins. "
           "Means use available CARs; lines carry no significance test.",
    )

    coverage = frame.groupby("year")["analyst_count"]
    quartiles = coverage.quantile([0.25, 0.5, 0.75]).unstack().reindex(years)
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.fill_between(quartiles.index, quartiles[0.25], quartiles[0.75],
                    color="#DBEAFE", label="25th–75th percentile")
    ax.plot(quartiles.index, quartiles[0.5], color=COLORS[0], marker="o", label="Median")
    ax.set(xlabel="Announcement year", ylabel="Analysts per earnings event")
    ax.set_xticks(list(years)[::2])
    ax.set_xlim(min(years) - 0.7, max(years) + 0.7)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend(frameon=False)
    ax.grid(alpha=0.15)
    finish(fig, output, "06_analyst_coverage", "Analyst coverage through time",
           f"Latest eligible forecast per broker–analyst pair · {span}",
           "The shaded band shows variation across events, using the pipeline's retained sample.")
    metadata["software"] = {
        "matplotlib": matplotlib.__version__, "pandas": pd.__version__, "numpy": np.__version__,
    }
    metadata["units"] = {"heatmap_and_drift": "basis points", "surprise_histogram": "percent"}
    metadata["groups"] = "Pooled midpoint-rank thirds, matching src.analysis.descriptive."
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Completed event_panel.csv")
    parser.add_argument("--output-dir", type=Path, required=True, help="New destination for PNG and PDF figures")
    args = parser.parse_args()
    try:
        if args.output_dir.exists():
            raise FileExistsError(f"{args.output_dir} already exists. Choose a fresh output directory.")
        args.output_dir.parent.mkdir(parents=True, exist_ok=True)
        with args.input.open("rb") as stream:
            before = hashlib.file_digest(stream, "sha256").hexdigest()
        panel = pd.read_csv(args.input, usecols=lambda column: column in REQUIRED)
        with tempfile.TemporaryDirectory(dir=args.output_dir.parent) as temporary:
            output = Path(temporary) / "figures"
            output.mkdir()
            metadata = create(panel, output)
            metadata["input_sha256"] = before
            with args.input.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != before:
                    raise ValueError("Input changed while figures were being generated.")
            (output / "figure_manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
            output.rename(args.output_dir)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"error: {exc}\n")
    print(f"Wrote six PNG figures and six PDF figures to {args.output_dir}")


if __name__ == "__main__":
    main()
