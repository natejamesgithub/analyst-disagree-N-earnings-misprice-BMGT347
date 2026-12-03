"""Draw the study's figures from an event panel."""
import argparse
from pathlib import Path
import tempfile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import numpy as np
import pandas as pd
from ..analysis import event_study, regressions
from ..analysis.panel import DISAGREEMENT_GROUPS, WINDOW_LABELS, load_panel, mean_test

INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SERIES = "#257de0"
# Ordinal blue ramp for Low / Some / High Disagreement (validated: one hue, monotone).
DISAGREEMENT_COLORS = dict(zip(DISAGREEMENT_GROUPS, ["#84b9f3", "#2370cd", "#0e3d7e"]))
# Diverging red <-> gray <-> blue for signed returns.
DIVERGING = LinearSegmentedColormap.from_list(
    "returns", ["#a32a2b", "#ec4647", "#efefef", "#519ced", "#0f4a96"],
)
LINE = 1.5  # points, about 2px


def style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 9,
        "text.color": INK,
        "axes.labelcolor": INK_2,
        "axes.edgecolor": AXIS,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "legend.frameon": False,
        "figure.dpi": 100,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
    })


def percent(axis, which="y", decimals=1):
    formatter = matplotlib.ticker.PercentFormatter(1.0, decimals=decimals)
    (axis.yaxis if which == "y" else axis.xaxis).set_major_formatter(formatter)


def end_labels(ax, labels, gap=0.06):
    """Direct-label line ends, nudging labels apart by ``gap`` of the y-range."""
    if not labels:
        return
    low, high = ax.get_ylim()
    space = gap * (high - low)
    placed = []
    for text, x, y in sorted(labels, key=lambda item: item[2]):
        if placed and y - placed[-1][2] < space:
            y = placed[-1][2] + space
        placed.append((text, x, y))
    for text, x, y in placed:
        ax.annotate(text, (x, y), xytext=(4, 0), textcoords="offset points", va="center",
                    color=INK_2, fontsize=8, annotation_clip=False)


def sue_distribution(panel):
    values = panel["sue"].dropna()
    low, high = values.quantile([0.01, 0.99])
    counts, edges = np.histogram(values.clip(low, high), bins=60)
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    ax.bar(edges[:-1], counts, width=np.diff(edges), align="edge", color=SERIES,
           edgecolor="white", linewidth=0.5)
    ax.axvline(0, color=INK_2, linewidth=0.8, linestyle=":")
    ax.set_title("Standardized earnings surprise")
    ax.set_xlabel("SUE = (actual EPS - consensus EPS) / price, clipped at 1st/99th percentiles")
    ax.set_ylabel("Events")
    percent(ax, "x")
    data = pd.DataFrame({"bin_left": edges[:-1], "bin_right": edges[1:], "events": counts,
                         "clip_low": low, "clip_high": high})
    return fig, data


def dispersion_distribution(panel):
    values = panel["dispersion"].dropna()
    values = values[values > 0]
    low, high = values.quantile([0.01, 0.99])
    edges = np.geomspace(low, high, 50)
    counts, _ = np.histogram(values.clip(low, high), bins=edges)
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    ax.bar(edges[:-1], counts, width=np.diff(edges), align="edge", color=SERIES,
           edgecolor="white", linewidth=0.5)
    ax.set_xscale("log")
    ticks = [t for t in (0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5)
             if low <= t <= high]
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_title("Analyst disagreement")
    ax.set_xlabel("Dispersion = SD of forecasts / |consensus| (log scale, clipped at 1st/99th percentiles)")
    ax.set_ylabel("Events")
    data = pd.DataFrame({"bin_left": edges[:-1], "bin_right": edges[1:], "events": counts,
                         "zero_dispersion_events": int((panel["dispersion"] == 0).sum())})
    return fig, data


def surprise_vs_disagreement(panel, bins=20):
    """Binned scatter: does surprise magnitude rise with disagreement?"""
    frame = panel.dropna(subset=["sue", "dispersion"]).copy()
    frame["bin"] = np.floor((frame["dispersion"].rank(method="average") - 0.5) / len(frame) * bins)
    rows = []
    for b, group in frame.groupby("bin"):
        absolute, signed = mean_test(group["abs_sue"]), mean_test(group["sue"])
        rows.append({
            "dispersion_percentile_mid": (b + 0.5) / bins,
            "dispersion_median": group["dispersion"].median(), "events": len(group),
            "abs_sue_mean": absolute["mean"], "abs_sue_se": absolute["se"],
            "sue_mean": signed["mean"], "sue_se": signed["se"],
        })
    data = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, column, title in [
        (axes[0], "abs_sue", "Surprise magnitude |SUE|"),
        (axes[1], "sue", "Signed surprise SUE"),
    ]:
        ax.errorbar(data["dispersion_percentile_mid"], data[f"{column}_mean"],
                    yerr=1.96 * data[f"{column}_se"], fmt="o", color=SERIES, markersize=5,
                    elinewidth=1, capsize=0, markeredgecolor="white", markeredgewidth=0.8)
        if column == "sue":
            ax.axhline(0, color=AXIS, linewidth=0.8)
        ax.set_title(title)
        ax.set_xlabel("Dispersion percentile (20 equal-count bins)")
        percent(ax, "x", 0)
        percent(ax, "y", 2)
    axes[0].set_ylabel("Mean with 95% CI")
    return fig, data


def path_summary(panel, paths):
    grouped = event_study.add_groups(panel)
    return event_study.cumulative_paths(grouped, paths)


def announcement_ar(summary, last=10):
    data = summary[(summary["disagreement_group"] == "All")
                   & summary["surprise_sign"].isin(["Negative", "Positive"])
                   & summary["day"].le(last)]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    for ax, sign in zip(axes, ["Negative", "Positive"]):
        frame = data[data["surprise_sign"] == sign]
        ax.bar(frame["day"], frame["ar_mean"], width=0.7, color=SERIES)
        ax.axhline(0, color=AXIS, linewidth=0.8)
        ax.set_title(f"{sign} surprises (n = {int(frame['events'].max()) if len(frame) else 0:,})")
        ax.set_xlabel("Trading days relative to announcement")
        percent(ax, "y", 2)
    axes[0].set_ylabel("Mean daily abnormal return")
    return fig, data.reset_index(drop=True)


def car_paths(summary):
    data = summary[summary["surprise_sign"].isin(["Negative", "Positive"])
                   & summary["disagreement_group"].isin(DISAGREEMENT_GROUPS)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    ends = {}
    for ax, sign in zip(axes, ["Negative", "Positive"]):
        ends[ax] = []
        for group in DISAGREEMENT_GROUPS:
            frame = data[(data["surprise_sign"] == sign) & (data["disagreement_group"] == group)]
            if frame.empty:
                continue
            color = DISAGREEMENT_COLORS[group]
            ax.fill_between(frame["day"], frame["car_mean"] - 1.96 * frame["car_se"],
                            frame["car_mean"] + 1.96 * frame["car_se"], color=color, alpha=0.15,
                            linewidth=0)
            ax.plot(frame["day"], frame["car_mean"], color=color, linewidth=LINE, label=group)
            ends[ax].append((group.split()[0], frame["day"].iloc[-1], frame["car_mean"].iloc[-1]))
        ax.axhline(0, color=AXIS, linewidth=0.8)
        ax.axvline(1.5, color=AXIS, linewidth=0.8, linestyle=":")
        ax.set_title(f"{sign} surprises")
        ax.set_xlabel("Trading days relative to announcement (drift window starts at +2)")
        percent(ax, "y", 1)
    for ax, labels in ends.items():
        end_labels(ax, labels)
    axes[0].set_ylabel("Mean CAR, 95% band")
    axes[1].legend(loc="upper left", fontsize=8)
    return fig, data.reset_index(drop=True)


def surprise_disagreement_heatmap(panel, windows=("car_m1_p1", "car_p2_p60")):
    grouped = event_study.add_groups(panel)
    rows = []
    for window in windows:
        means = grouped.groupby(["surprise_quintile", "disagreement_group"], observed=False)[window]
        for (surprise, disagreement), values in means:
            rows.append({"window": window, "surprise_quintile": surprise,
                         "disagreement_group": disagreement, "events": int(values.count()),
                         "mean": values.mean()})
    data = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, len(windows), figsize=(5.2 * len(windows), 3.8),
                             layout="constrained")
    axes = np.atleast_1d(axes)
    for ax, window in zip(axes, windows):
        grid = data[data["window"] == window].pivot(
            index="surprise_quintile", columns="disagreement_group", values="mean",
        ).reindex(columns=DISAGREEMENT_GROUPS)
        bound = np.nanmax(np.abs(grid.to_numpy())) if np.isfinite(grid.to_numpy()).any() else 1.0
        norm = TwoSlopeNorm(vcenter=0, vmin=-bound, vmax=bound)
        image = ax.imshow(grid.to_numpy(), cmap=DIVERGING, norm=norm, aspect="auto")
        for (i, j), value in np.ndenumerate(grid.to_numpy()):
            if np.isfinite(value):
                dark = abs(value) > 0.55 * bound
                ax.text(j, i, f"{value:.2%}", ha="center", va="center", fontsize=8,
                        color="white" if dark else INK)
        ax.set_xticks(range(3), [g.split()[0] for g in DISAGREEMENT_GROUPS])
        ax.set_yticks(range(len(grid)), grid.index.astype(str))
        ax.set_xlabel("Analyst disagreement (within-quarter terciles)")
        ax.set_title(f"Mean {WINDOW_LABELS[window]}")
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(False)
        colorbar = fig.colorbar(image, ax=ax, shrink=0.8, pad=0.03)
        colorbar.ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=1))
        colorbar.outline.set_visible(False)
    axes[0].set_ylabel("Earnings surprise (within-quarter quintiles)")
    return fig, data


def interaction_effect(panel, windows=("car_m1_p1", "car_p2_p60")):
    """Fitted CAR across SUE at the 25th/50th/75th dispersion percentiles, full model."""
    rows = []
    levels = dict(zip(DISAGREEMENT_GROUPS, ["p25", "p50", "p75"]))
    for window in windows:
        sample = regressions.prepare_sample(panel, window, regressions.MODELS["full"])
        result = regressions.fit(sample, regressions.MODELS["full"], year_effects=True)
        terms = ["sue", "dispersion", "sue_x_dispersion"]
        beta = result.params[terms].to_numpy()
        cov = result.cov_params().loc[terms, terms].to_numpy()
        grid = np.linspace(*sample["sue"].quantile([0.05, 0.95]), 41)
        for group, q in zip(DISAGREEMENT_GROUPS, [0.25, 0.5, 0.75]):
            d = sample["dispersion"].quantile(q)
            # Effect relative to a zero surprise at the same dispersion: sue * (b1 + b3 d).
            design = np.column_stack([grid, np.zeros_like(grid), grid * d])
            fitted = design @ beta
            se = np.sqrt(np.einsum("ij,jk,ik->i", design, cov, design))
            rows.extend({
                "window": window, "dispersion_level": levels[group], "dispersion": d,
                "sue": s, "fitted_car": f, "se": e,
            } for s, f, e in zip(grid, fitted, se))
    data = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, len(windows), figsize=(4.8 * len(windows), 3.6))
    axes = np.atleast_1d(axes)
    for ax, window in zip(axes, windows):
        for group, level in levels.items():
            frame = data[(data["window"] == window) & (data["dispersion_level"] == level)]
            color = DISAGREEMENT_COLORS[group]
            ax.fill_between(frame["sue"], frame["fitted_car"] - 1.96 * frame["se"],
                            frame["fitted_car"] + 1.96 * frame["se"], color=color, alpha=0.15,
                            linewidth=0)
            ax.plot(frame["sue"], frame["fitted_car"], color=color, linewidth=LINE,
                    label=f"Dispersion {level} ({frame['dispersion'].iloc[0]:.3f})")
        ax.axhline(0, color=AXIS, linewidth=0.8)
        ax.axvline(0, color=AXIS, linewidth=0.8)
        ax.set_title(f"Fitted {WINDOW_LABELS[window]}")
        ax.set_xlabel("SUE (5th to 95th percentile)")
        percent(ax, "x", 1)
        percent(ax, "y", 1)
    axes[0].set_ylabel("CAR relative to SUE = 0, 95% band")
    axes[-1].legend(loc="upper left", fontsize=8)
    return fig, data


def draw(panel, paths=None):
    """Return {name: (figure, data)} for every figure the inputs support."""
    style()
    figures = {
        "sue_distribution": sue_distribution(panel),
        "dispersion_distribution": dispersion_distribution(panel),
        "surprise_vs_disagreement": surprise_vs_disagreement(panel),
        "surprise_disagreement_heatmap": surprise_disagreement_heatmap(panel),
        "interaction_effect": interaction_effect(panel),
    }
    if paths is not None:
        summary = path_summary(panel, paths)
        figures["announcement_ar"] = announcement_ar(summary)
        figures["car_paths"] = car_paths(summary)
    return figures


def write(destination, figures):
    """Save every figure and its data into a new directory, all at once."""
    destination = destination.resolve()
    if destination.exists():
        raise FileExistsError(f"Output directory already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".figures-") as temp:
        staging = Path(temp) / "output"
        staging.mkdir()
        for name, (fig, data) in figures.items():
            fig.savefig(staging / f"{name}.png", facecolor="white")
            plt.close(fig)
            data.to_csv(staging / f"{name}.csv", index=False)
        staging.rename(destination)


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--input", type=Path, required=True, help="Pipeline event_panel.csv")
    cli.add_argument("--paths", type=Path, help="Pipeline event_abnormal_returns.csv")
    cli.add_argument("--output-dir", type=Path, required=True, help="A new directory for the figures")
    args = cli.parse_args()
    try:
        panel = load_panel(args.input)
        paths = pd.read_csv(args.paths) if args.paths else None
        figures = draw(panel, paths)
        write(args.output_dir, figures)
    except (OSError, ValueError) as exc:
        cli.exit(2, f"error: {exc}\n")
    print(f"Wrote {len(figures)} figures to {args.output_dir}")


if __name__ == "__main__":
    main()