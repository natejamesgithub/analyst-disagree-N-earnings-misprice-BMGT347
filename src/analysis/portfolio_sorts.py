"""Two-way portfolio sorts on earnings surprise and analyst disagreement."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from ..data.storage import publish
from .event_study import add_groups, clustered_mean
from .panel import DISAGREEMENT_GROUPS, RETURNS, load_panel, mean_test

SURPRISE = [f"SUE Q{i}" for i in range(1, 6)]


def quarterly_cells(panel, window):
    """Mean return per quarter and surprise × disagreement cell, quarters as rows."""
    cells = panel.dropna(subset=[window]).groupby(
        ["quarter", "surprise_quintile", "disagreement_group"], observed=True,
    )[window].mean()
    return cells.unstack(["surprise_quintile", "disagreement_group"])


def series_test(series):
    """Time-series mean test over quarters that have the statistic."""
    result = mean_test(series)
    return {"quarters": result["n"], "mean": result["mean"], "se": result["se"], "t": result["t"]}


def cell_table(panel):
    rows = []
    for window in RETURNS:
        for (surprise, disagreement), frame in panel.groupby(
            ["surprise_quintile", "disagreement_group"], observed=False,
        ):
            rows.append({
                "window": window, "surprise_quintile": surprise,
                "disagreement_group": disagreement,
                **clustered_mean(frame[window], frame["quarter"]),
            })
    return pd.DataFrame(rows)


def spread_table(panel):
    """Quarterly-portfolio spreads and their difference across disagreement groups."""
    rows = []
    for window in RETURNS:
        cells = quarterly_cells(panel, window)

        def cell(surprise, disagreement):
            key = (surprise, disagreement)
            return cells[key] if key in cells else pd.Series(np.nan, index=cells.index)

        spreads = {d: cell("SUE Q5", d) - cell("SUE Q1", d) for d in DISAGREEMENT_GROUPS}
        for disagreement, series in spreads.items():
            rows.append({
                "window": window, "statistic": "Q5 - Q1 surprise spread",
                "disagreement_group": disagreement, "surprise_quintile": "Q5 - Q1",
                **series_test(series),
            })
        rows.append({
            "window": window, "statistic": "Spread difference (High - Low disagreement)",
            "disagreement_group": "High - Low", "surprise_quintile": "Q5 - Q1",
            **series_test(spreads["High Disagreement"] - spreads["Low Disagreement"]),
        })
        for surprise in SURPRISE:
            rows.append({
                "window": window, "statistic": "High - Low disagreement",
                "disagreement_group": "High - Low", "surprise_quintile": surprise,
                **series_test(cell(surprise, "High Disagreement") - cell(surprise, "Low Disagreement")),
            })
    return pd.DataFrame(rows)


def mean_grid(cells):
    """Pivot cell means into the paper's surprise-by-disagreement layout."""
    grid = cells.pivot_table(
        index=["window", "surprise_quintile"], columns="disagreement_group",
        values="mean", observed=False, sort=False,
    )
    return grid.reindex(columns=DISAGREEMENT_GROUPS).reset_index()


def run(panel):
    panel = add_groups(panel)
    cells = cell_table(panel)
    return {
        "portfolio_cells": cells,
        "portfolio_grid": mean_grid(cells),
        "portfolio_spreads": spread_table(panel),
    }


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
    print(f"Wrote portfolio sorts for {len(panel)} events to {args.output_dir}")


if __name__ == "__main__":
    main()