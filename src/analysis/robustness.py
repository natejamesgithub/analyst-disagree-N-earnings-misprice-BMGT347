"""Re-estimate the full interaction model under alternative samples and definitions."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from ..data.storage import publish
from . import regressions
from .panel import RETURNS, WINDOW_LABELS, load_panel, quantile_groups

TERMS = ["sue", "dispersion", "sue_x_dispersion"]
FULL = regressions.MODELS["full"]


def add_split_columns(panel):
    """Within-quarter median splits and percentile ranks used by the variants."""
    panel = panel.copy()
    by = panel["quarter"]
    for column, name in [
        ("log_market_cap", "size_half"), ("analyst_count", "coverage_half"),
        ("volatility", "volatility_half"), ("book_to_market", "btm_half"),
    ]:
        panel[name] = quantile_groups(panel[column], 2, by)

    def percentile(column):
        def rank(values):
            return (values.rank(method="average") - 0.5) / values.count()
        return panel[column].groupby(by, group_keys=False).apply(rank).reindex(panel.index)

    panel["dispersion_rank"] = percentile("dispersion")
    panel["sue_rank"] = percentile("sue") - 0.5
    return panel


def variants(panel):
    """(group, name, subsample, options) for every robustness specification."""
    split = [
        ("Surprise sign", "Positive SUE", panel["sue"] > 0),
        ("Surprise sign", "Negative SUE", panel["sue"] < 0),
        ("Firm size", "Large firms", panel["size_half"] == 2),
        ("Firm size", "Small firms", panel["size_half"] == 1),
        ("Analyst coverage", "High coverage", panel["coverage_half"] == 2),
        ("Analyst coverage", "Low coverage", panel["coverage_half"] == 1),
        ("Volatility", "High volatility", panel["volatility_half"] == 2),
        ("Volatility", "Low volatility", panel["volatility_half"] == 1),
        ("Valuation", "High book-to-market", panel["btm_half"] == 2),
        ("Valuation", "Low book-to-market", panel["btm_half"] == 1),
        ("Sample period", "2005-2014", panel["year"] <= 2014),
        ("Sample period", "2015-2025", panel["year"] >= 2015),
    ]
    everyone = pd.Series(True, index=panel.index)
    yield "Baseline", "Full model", everyone, {}
    for group, name, mask in split:
        yield group, name, mask, {}
    yield "Disagreement measure", "Price-scaled dispersion", everyone, {"disagreement": "dispersion_price"}
    yield "Disagreement measure", "Dispersion percentile rank", everyone, {"disagreement": "dispersion_rank"}
    yield "Surprise measure", "SUE percentile rank", everyone, {"surprise": "sue_rank"}
    yield "Outliers", "No winsorization", everyone, {"winsor": (0.0, 1.0)}
    yield "Outliers", "5% winsorization", everyone, {"winsor": (0.05, 0.95)}
    yield "Outliers", "Winsorized outcome", everyone, {"trim_outcome": True}
    yield "Estimation", "No year effects", everyone, {"year_effects": False}
    yield "Estimation", "Firm-clustered errors", everyone, {"cluster": ("permno",)}


def estimate(panel, window, surprise="sue", disagreement="dispersion", winsor=(0.01, 0.99),
             trim_outcome=False, year_effects=True, cluster=("permno", "quarter")):
    """Fit the full model for one variant; ``None`` if the sample is too small."""
    sample = regressions.prepare_sample(
        panel, window, FULL, surprise=surprise, disagreement=disagreement,
        winsor=winsor, trim_outcome=trim_outcome,
    )
    if len(sample) <= len(FULL) + sample["year"].nunique() + 1:
        return None, sample
    return regressions.fit(sample, FULL, year_effects, cluster), sample


def run(panel):
    panel = add_split_columns(panel)
    rows = []
    for group, name, mask, options in variants(panel):
        for window in RETURNS:
            result, sample = estimate(panel[mask], window, **options)
            row = {"group": group, "variant": name, "window": window, "n": len(sample)}
            if result is not None:
                row.update(r2=result.rsquared, firms=sample["permno"].nunique())
                for term in TERMS:
                    row.update({
                        f"{term}_coef": result.params[term], f"{term}_se": result.bse[term],
                        f"{term}_t": result.tvalues[term], f"{term}_p": result.pvalues[term],
                    })
            rows.append(row)
    table = pd.DataFrame(rows)
    return {"robustness_interaction": table, "robustness_table": summary_table(table)}


def summary_table(table):
    """Interaction coefficient with stars and t-statistic, variants by windows."""
    if "sue_x_dispersion_coef" not in table:
        return table[["group", "variant"]].drop_duplicates()
    cell = np.where(
        table["sue_x_dispersion_coef"].notna(),
        table["sue_x_dispersion_coef"].map("{:.3f}".format)
        + table["sue_x_dispersion_p"].map(lambda p: regressions.stars(p) if pd.notna(p) else "")
        + " (" + table["sue_x_dispersion_t"].map("{:.2f}".format) + ")",
        "",
    )
    wide = table.assign(cell=cell, label=table["window"].map(WINDOW_LABELS)).pivot_table(
        index=["group", "variant"], columns="label", values="cell", aggfunc="first", sort=False,
    )
    return wide.reindex(columns=[WINDOW_LABELS[w] for w in RETURNS]).reset_index()


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--input", type=Path, required=True, help="Pipeline event_panel.csv")
    cli.add_argument("--output-dir", type=Path, required=True, help="A new directory for the tables")
    args = cli.parse_args()
    try:
        panel = load_panel(args.input)
        publish(args.output_dir, run(panel))
    except (OSError, ValueError) as exc:
        cli.exit(2, f"error: {exc}\n")
    print(f"Wrote robustness checks for {len(panel)} events to {args.output_dir}")


if __name__ == "__main__":
    main()