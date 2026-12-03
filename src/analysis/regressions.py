"""Estimate the benchmark and interaction regressions of abnormal returns."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from ..data.storage import publish
from .panel import CONTROLS, RETURNS, WINDOW_LABELS, load_panel, winsorize

MODELS = {
    "benchmark_1": ["sue"],
    "benchmark_2": ["sue", "dispersion"],
    "interaction": ["sue", "dispersion", "sue_x_dispersion"],
    "full": ["sue", "dispersion", "sue_x_dispersion", *CONTROLS],
}
FIXED_EFFECTS = {"full": True}


def prepare_sample(panel, outcome, regressors, surprise="sue", disagreement="dispersion", winsor=(0.01, 0.99), trim_outcome=False):
    """Return complete cases with winsorized regressors and the interaction term."""
    base = [c for c in regressors if c not in ("sue", "dispersion", "sue_x_dispersion")]
    needed = list(dict.fromkeys([outcome, surprise, disagreement, *base]))
    sample = panel.dropna(subset=needed).copy()
    sample["sue"] = sample[surprise]
    sample["dispersion"] = sample[disagreement]
    for column in ["sue", "dispersion", *base]:
        sample[column] = winsorize(sample[column], *winsor)
    sample["sue_x_dispersion"] = sample["sue"] * sample["dispersion"]
    sample["y"] = winsorize(sample[outcome], *winsor) if trim_outcome else sample[outcome]
    return sample


def fit(sample, regressors, year_effects=False, cluster=("permno", "quarter")):
    """OLS of ``y`` on regressors with standard errors clustered on ``cluster``."""
    formula = "y ~ " + " + ".join(regressors) + (" + C(year)" if year_effects else "")
    groups = np.column_stack([pd.factorize(sample[c])[0] for c in cluster])
    if groups.shape[1] == 1:
        groups = groups[:, 0]
    usable = all(sample[c].nunique() > 1 for c in cluster)
    kwargs = {"cov_type": "cluster", "cov_kwds": {"groups": groups}} if usable else {"cov_type": "HC1"}
    return smf.ols(formula, data=sample).fit(**kwargs)


def coefficients(result, **keys):
    """Tidy coefficient rows, without the year-effect dummies."""
    table = pd.DataFrame({
        "term": result.params.index, "coef": result.params.to_numpy(),
        "se": result.bse.to_numpy(), "t": result.tvalues.to_numpy(),
        "p": result.pvalues.to_numpy(),
    })
    table = table[~table["term"].str.startswith("C(year)")]
    for name, value in reversed(keys.items()):
        table.insert(0, name, value)
    return table


def fit_statistics(result, sample, **keys):
    return {
        **keys, "n": int(result.nobs), "firms": sample["permno"].nunique(),
        "quarters": sample["quarter"].nunique(), "r2": result.rsquared,
        "adj_r2": result.rsquared_adj, "cov_type": result.cov_type,
    }


def economic_magnitude(result, sample):
    """How much the SUE slope, and a 1-SD surprise's return, change across the dispersion IQR."""
    if "sue_x_dispersion" not in result.params:
        return {}
    q1, q3 = sample["dispersion"].quantile([0.25, 0.75])
    slope_change = result.params["sue_x_dispersion"] * (q3 - q1)
    return {
        "dispersion_iqr": q3 - q1,
        "sue_slope_at_p25": result.params["sue"] + result.params["sue_x_dispersion"] * q1,
        "sue_slope_at_p75": result.params["sue"] + result.params["sue_x_dispersion"] * q3,
        "sue_slope_change_iqr": slope_change,
        "one_sd_sue_return_change_iqr": slope_change * sample["sue"].std(ddof=1),
    }


def window_models(panel, window, winsor=(0.01, 0.99)):
    """Fit all benchmark models on one common sample for ``window``."""
    sample = prepare_sample(panel, window, MODELS["full"], winsor=winsor)
    coef_rows, fit_rows, tests = [], [], []
    results = {}
    for model, regressors in MODELS.items():
        result = fit(sample, regressors, FIXED_EFFECTS.get(model, False))
        results[model] = result
        coef_rows.append(coefficients(result, window=window, model=model))
        fit_rows.append({
            **fit_statistics(result, sample, window=window, model=model),
            **economic_magnitude(result, sample),
        })
    full = results["full"]
    for name, hypothesis in {
        "dispersion terms jointly zero": "dispersion = 0, sue_x_dispersion = 0",
        "interaction zero": "sue_x_dispersion = 0",
    }.items():
        wald = full.wald_test(hypothesis, scalar=True)
        tests.append({
            "window": window, "model": "full", "test": name,
            "statistic": float(wald.statistic), "df": int(wald.df_denom) if wald.df_denom else None,
            "p": float(wald.pvalue),
        })
    base = results["benchmark_1"].rsquared
    for row in fit_rows:
        row["r2_gain_over_benchmark_1"] = row["r2"] - base
    return pd.concat(coef_rows), pd.DataFrame(fit_rows), pd.DataFrame(tests)


def reaction_model(panel, winsor=(0.01, 0.99)):
    """Does disagreement predict larger absolute announcement returns?"""
    frame = panel.assign(abs_car_m1_p1=panel["car_m1_p1"].abs())
    regressors = ["dispersion", "abs_sue", *CONTROLS]
    sample = prepare_sample(frame, "abs_car_m1_p1", regressors, winsor=winsor)
    result = fit(sample, regressors, year_effects=True)
    return (
        coefficients(result, window="abs_car_m1_p1", model="reaction"),
        pd.DataFrame([fit_statistics(result, sample, window="abs_car_m1_p1", model="reaction")]),
    )


def stars(p):
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.1 else ""


def paper_table(coefs, fits):
    """Coefficients with significance stars over t-statistics, one column per model."""
    coefs = coefs.assign(
        column=coefs["window"].map(WINDOW_LABELS).fillna(coefs["window"]) + " " + coefs["model"],
        estimate=coefs["coef"].map("{:.4f}".format) + coefs["p"].map(stars),
        tstat="(" + coefs["t"].map("{:.2f}".format) + ")",
    )
    order = list(dict.fromkeys(coefs["term"]))
    long = pd.concat([
        coefs[["term", "column", "estimate"]].rename(columns={"estimate": "value"}).assign(row=0),
        coefs[["term", "column", "tstat"]].rename(columns={"tstat": "value"}).assign(row=1),
    ])
    wide = long.pivot_table(index=["term", "row"], columns="column", values="value",
                            aggfunc="first", sort=False)
    wide = wide.reindex(pd.MultiIndex.from_product([order, [0, 1]], names=["term", "row"]))
    columns = list(dict.fromkeys(coefs["column"]))
    wide = wide[columns].reset_index()
    wide["term"] = wide["term"].where(wide["row"].eq(0), "")
    fits = fits.assign(
        column=fits["window"].map(WINDOW_LABELS).fillna(fits["window"]) + " " + fits["model"],
    ).set_index("column")
    footer = pd.DataFrame([
        {"term": "Year effects", **{c: "Yes" if c.endswith(("full", "reaction")) else "No" for c in columns}},
        {"term": "Observations", **{c: f"{fits.loc[c, 'n']:,}" for c in columns}},
        {"term": "R-squared", **{c: f"{fits.loc[c, 'r2']:.4f}" for c in columns}},
    ])
    return pd.concat([wide.drop(columns="row"), footer], ignore_index=True).fillna("")


def run(panel, winsor=(0.01, 0.99)):
    coefs, fits, tests = zip(*(window_models(panel, w, winsor) for w in RETURNS))
    reaction_coefs, reaction_fit = reaction_model(panel, winsor)
    coefs = pd.concat([*coefs, reaction_coefs], ignore_index=True)
    fits = pd.concat([*fits, reaction_fit], ignore_index=True)
    return {
        "regression_coefficients": coefs,
        "regression_fit": fits,
        "regression_tests": pd.concat(tests, ignore_index=True),
        "regression_table": paper_table(coefs, fits),
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--input", type=Path, required=True, help="Pipeline event_panel.csv")
    cli.add_argument("--output-dir", type=Path, required=True, help="A new directory for the tables")
    cli.add_argument("--winsor", type=float, default=0.01,
                     help="Winsorize regressors at this tail share (0 disables)")
    args = cli.parse_args()
    try:
        panel = load_panel(args.input)
        publish(args.output_dir, run(panel, (args.winsor, 1 - args.winsor)))
    except (OSError, ValueError) as exc:
        cli.exit(2, f"error: {exc}\n")
    print(f"Wrote regressions for {len(panel)} events to {args.output_dir}")


if __name__ == "__main__":
    main()