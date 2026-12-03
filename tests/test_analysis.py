from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import warnings
import numpy as np
import pandas as pd
from examples import synthetic_panel
from src.analysis import descriptive, event_study, portfolio_sorts, regressions, robustness
from src.analysis.panel import mean_test, prepare, quantile_groups, winsorize

ROOT = Path(__file__).resolve().parents[1]


def synthetic(firms=120, quarters=24, seed=3, **kwargs):
    panel, paths = synthetic_panel.make_synthetic(firms, quarters, seed, **kwargs)
    return prepare(panel), paths


class PanelHelpersTest(unittest.TestCase):
    def test_prepare_validates_and_cleans(self):
        panel, _ = synthetic(firms=5, quarters=2)
        with self.assertRaisesRegex(ValueError, "missing columns: dispersion"):
            prepare(panel.drop(columns="dispersion"))
        raw = panel.copy()
        raw.loc[0, "sue"] = np.inf
        raw["announcement_date"] = raw["announcement_date"].dt.strftime("%Y-%m-%d")
        cleaned = prepare(raw)
        self.assertTrue(np.isnan(cleaned.loc[0, "sue"]))
        self.assertEqual(cleaned.loc[0, "quarter"], str(cleaned.loc[0, "announcement_date"].to_period("Q")))
        self.assertAlmostEqual(cleaned.loc[1, "log_analyst_count"], np.log(cleaned.loc[1, "analyst_count"]))

    def test_winsorize_clips_tails_and_keeps_missing(self):
        values = pd.Series([*range(1, 101), np.nan], dtype=float)
        clipped = winsorize(values, 0.05, 0.95)
        self.assertAlmostEqual(clipped.min(), values.quantile(0.05))
        self.assertAlmostEqual(clipped.max(), values.quantile(0.95))
        self.assertTrue(np.isnan(clipped.iloc[-1]))
        pd.testing.assert_series_equal(winsorize(values, 0, 1), values)

    def test_quantile_groups_within_period_and_ties(self):
        values = pd.Series([1, 2, 3, 4, 5, 6, 10, 20, 30, 40, 50, 60.0])
        period = pd.Series(["A"] * 6 + ["B"] * 6)
        groups = quantile_groups(values, 3, period)
        # Each period is ranked on its own, so both get two events per tercile.
        self.assertEqual(groups.tolist(), [1, 1, 2, 2, 3, 3] * 2)
        ties = quantile_groups(pd.Series([1, 1, 1, 1, 2, 3.0]), 3)
        self.assertEqual(ties.iloc[:4].nunique(), 1)
        labelled = quantile_groups(values, 3, period, ["L", "M", "H"])
        self.assertEqual(labelled.iloc[0], "L")
        self.assertEqual(list(labelled.cat.categories), ["L", "M", "H"])

    def test_quantile_groups_skip_thin_periods_and_missing(self):
        values = pd.Series([1, 2, 3, 4, np.nan, 5.0])
        period = pd.Series(["A", "A", "A", "A", "A", "B"])
        groups = quantile_groups(values, 3, period)
        self.assertTrue(groups.iloc[4:].isna().all())
        self.assertTrue(groups.iloc[:4].notna().all())

    def test_mean_test(self):
        result = mean_test([1.0, 2.0, 3.0, np.nan])
        self.assertEqual(result["n"], 3)
        self.assertAlmostEqual(result["mean"], 2.0)
        self.assertAlmostEqual(result["se"], 1 / np.sqrt(3))
        self.assertAlmostEqual(result["t"], 2 * np.sqrt(3))


class EventStudyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel, cls.paths = synthetic()
        cls.grouped = event_study.add_groups(cls.panel)

    def test_clustered_mean_matches_plain_mean(self):
        values = pd.Series([0.01, 0.03, -0.02, 0.04, np.nan])
        clusters = pd.Series(["a", "a", "b", "b", "b"])
        result = event_study.clustered_mean(values, clusters)
        self.assertEqual(result["n"], 4)
        self.assertAlmostEqual(result["mean"], 0.015)
        self.assertGreater(result["se_cluster"], 0)
        single = event_study.clustered_mean(values, pd.Series(["a"] * 5))
        self.assertTrue(np.isnan(single["t_cluster"]))

    def test_groups_cover_events_with_signals(self):
        observed = self.grouped["sue"].notna() & self.grouped["dispersion"].notna()
        self.assertTrue(self.grouped.loc[observed, "surprise_quintile"].notna().all())
        self.assertTrue(self.grouped.loc[observed, "disagreement_group"].notna().all())
        zero = self.grouped["sue"] == 0
        self.assertTrue((self.grouped.loc[zero, "surprise_sign"] == "Zero").all())

    def test_window_means_partition_the_sample(self):
        table = event_study.window_means(self.grouped)
        window = table[table["window"] == "car_m1_p1"]
        total = window.loc[window["grouping"] == "all", "n"].item()
        self.assertEqual(total, self.panel["car_m1_p1"].count())
        self.assertEqual(window.loc[window["grouping"] == "surprise_sign", "n"].sum(), total)
        overall = window.loc[window["grouping"] == "all", "mean"].item()
        self.assertAlmostEqual(overall, self.panel["car_m1_p1"].mean())

    def test_extreme_surprise_spread_has_the_generated_sign(self):
        table = event_study.high_minus_low(self.grouped)
        row = table[(table["grouping"] == "surprise_quintile") & (table["window"] == "car_m1_p1")]
        self.assertGreater(row["difference"].item(), 0)
        self.assertGreater(row["t"].item(), 5)

    def test_cumulative_paths_use_complete_events_only(self):
        paths = self.paths.copy()
        dropped = paths[(paths["permno"] == 10001) & (paths["day"] == 30)].index[0]
        paths = paths.drop(index=dropped)
        table = event_study.cumulative_paths(self.grouped, paths)
        overall = table[(table["surprise_sign"] == "All") & (table["disagreement_group"] == "All")]
        self.assertEqual(overall["events"].iloc[0], len(self.panel) - 1)
        self.assertEqual(overall["day"].tolist(), list(range(-1, 61)))
        # The cumulative mean at day +1 is the mean CAR[-1,+1] over the same events.
        incomplete = (self.panel["permno"] == 10001) & (
            self.panel["pends"] == self.paths.loc[dropped, "pends"]
        )
        expected = self.panel.loc[~incomplete, "car_m1_p1"].mean()
        self.assertAlmostEqual(overall.loc[overall["day"] == 1, "car_mean"].item(), expected)
        self.assertAlmostEqual(overall["ar_mean"].cumsum().iloc[-1], overall["car_mean"].iloc[-1])


class PortfolioSortTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel, _ = synthetic()
        cls.tables = portfolio_sorts.run(cls.panel)

    def test_grid_layout(self):
        grid = self.tables["portfolio_grid"]
        self.assertEqual(len(grid), 4 * 5)
        self.assertEqual(list(grid.columns[-3:]), ["Low Disagreement", "Some Disagreement", "High Disagreement"])

    def test_cell_mean_matches_direct_calculation(self):
        grouped = event_study.add_groups(self.panel)
        cell = grouped[(grouped["surprise_quintile"] == "SUE Q5")
                       & (grouped["disagreement_group"] == "High Disagreement")]
        cells = self.tables["portfolio_cells"]
        row = cells[(cells["window"] == "abret_0") & (cells["surprise_quintile"] == "SUE Q5")
                    & (cells["disagreement_group"] == "High Disagreement")]
        self.assertAlmostEqual(row["mean"].item(), cell["abret_0"].mean())
        self.assertEqual(row["n"].item(), cell["abret_0"].count())

    def test_spread_difference_detects_generated_interaction(self):
        spreads = self.tables["portfolio_spreads"]
        row = spreads[(spreads["window"] == "abret_0")
                      & (spreads["statistic"] == "Spread difference (High - Low disagreement)")]
        self.assertEqual(row["quarters"].item(), self.panel["quarter"].nunique())
        self.assertGreater(row["mean"].item(), 0)
        self.assertGreater(row["t"].item(), 3)

    def test_quarterly_spread_is_a_time_series_mean(self):
        grouped = event_study.add_groups(self.panel)
        cells = portfolio_sorts.quarterly_cells(grouped, "abret_0")
        spread = cells[("SUE Q5", "Low Disagreement")] - cells[("SUE Q1", "Low Disagreement")]
        spreads = self.tables["portfolio_spreads"]
        row = spreads[(spreads["window"] == "abret_0")
                      & (spreads["statistic"] == "Q5 - Q1 surprise spread")
                      & (spreads["disagreement_group"] == "Low Disagreement")]
        self.assertAlmostEqual(row["mean"].item(), spread.mean())
        self.assertAlmostEqual(row["se"].item(), spread.std(ddof=1) / np.sqrt(spread.count()))


class RegressionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        warnings.simplefilter("ignore", RuntimeWarning)
        cls.panel, _ = synthetic(firms=250, quarters=24, daily_noise=0.004)

    def test_recovers_known_coefficients_without_winsorizing(self):
        sample = regressions.prepare_sample(self.panel, "abret_0", regressions.MODELS["full"], winsor=(0, 1))
        result = regressions.fit(sample, regressions.MODELS["full"], year_effects=True)
        for term, truth in [("sue", synthetic_panel.ANNOUNCE),
                            ("sue_x_dispersion", synthetic_panel.INTERACTION_0)]:
            self.assertLess(abs(result.params[term] - truth), 3 * result.bse[term], term)
        sample = regressions.prepare_sample(self.panel, "car_p2_p60", regressions.MODELS["full"], winsor=(0, 1))
        result = regressions.fit(sample, regressions.MODELS["full"], year_effects=True)
        self.assertLess(abs(result.params["sue_x_dispersion"] - synthetic_panel.INTERACTION_DRIFT),
                        3 * result.bse["sue_x_dispersion"])
        self.assertEqual(result.cov_type, "cluster")

    def test_no_interaction_when_dispersion_is_unrelated(self):
        panel = self.panel.copy()
        rng = np.random.default_rng(11)
        panel["dispersion"] = rng.permutation(panel["dispersion"].to_numpy())
        sample = regressions.prepare_sample(panel, "abret_0", regressions.MODELS["full"])
        result = regressions.fit(sample, regressions.MODELS["full"], year_effects=True)
        # With dispersion shuffled, the interaction is noise. The bound is wide to avoid
        # flakiness; the real effect above has t > 20.
        self.assertLess(abs(result.tvalues["sue_x_dispersion"]), 4)

    def test_models_share_one_sample_and_nest(self):
        coefs, fits, tests = regressions.window_models(self.panel, "car_m1_p1")
        self.assertEqual(fits["n"].nunique(), 1)
        expected = self.panel.dropna(subset=["car_m1_p1", "sue", "dispersion", "log_market_cap",
                                             "book_to_market", "momentum", "volatility",
                                             "log_analyst_count"])
        self.assertEqual(fits["n"].iloc[0], len(expected))
        r2 = fits.set_index("model")["r2"]
        self.assertLessEqual(r2["benchmark_1"], r2["benchmark_2"] + 1e-12)
        self.assertLessEqual(r2["benchmark_2"], r2["interaction"] + 1e-12)
        self.assertFalse(coefs["term"].str.startswith("C(year)").any())
        full_terms = coefs.loc[coefs["model"] == "full", "term"].tolist()
        self.assertIn("sue_x_dispersion", full_terms)
        self.assertTrue(np.isfinite(coefs.loc[coefs["term"].isin(["sue", "sue_x_dispersion"]), "se"]).all())
        self.assertEqual(set(tests["test"]), {"dispersion terms jointly zero", "interaction zero"})
        self.assertTrue((tests["p"] < 0.01).all())

    def test_interaction_formed_after_winsorizing(self):
        sample = regressions.prepare_sample(self.panel, "abret_0", ["sue", "dispersion", "sue_x_dispersion"])
        np.testing.assert_allclose(sample["sue_x_dispersion"], sample["sue"] * sample["dispersion"])
        self.assertLessEqual(sample["dispersion"].max(), self.panel["dispersion"].quantile(0.99) + 1e-12)
        # The outcome is not trimmed by default.
        pd.testing.assert_series_equal(sample["y"], sample["abret_0"], check_names=False)

    def test_economic_magnitude(self):
        sample = regressions.prepare_sample(self.panel, "abret_0", regressions.MODELS["interaction"])
        result = regressions.fit(sample, regressions.MODELS["interaction"])
        magnitude = regressions.economic_magnitude(result, sample)
        self.assertAlmostEqual(
            magnitude["sue_slope_at_p75"] - magnitude["sue_slope_at_p25"],
            magnitude["sue_slope_change_iqr"],
        )

    def test_run_outputs_and_paper_table(self):
        tables = regressions.run(self.panel)
        self.assertEqual(set(tables), {"regression_coefficients", "regression_fit",
                                       "regression_tests", "regression_table"})
        table = tables["regression_table"]
        self.assertEqual(len(table.columns), 1 + 4 * 4 + 1)  # term + 16 models + reaction
        self.assertEqual(table["term"].iloc[-1], "R-squared")
        self.assertIn("sue_x_dispersion", table["term"].tolist())
        reaction = tables["regression_coefficients"].query("model == 'reaction'")
        self.assertIn("dispersion", reaction["term"].tolist())

    def test_stars(self):
        self.assertEqual(regressions.stars(0.001), "***")
        self.assertEqual(regressions.stars(0.03), "**")
        self.assertEqual(regressions.stars(0.07), "*")
        self.assertEqual(regressions.stars(0.2), "")


class RobustnessTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        warnings.simplefilter("ignore", RuntimeWarning)
        cls.panel, _ = synthetic(firms=150, quarters=48)
        cls.tables = robustness.run(cls.panel)
        cls.table = cls.tables["robustness_interaction"]

    def test_every_variant_and_window_present(self):
        variants = list(robustness.variants(robustness.add_split_columns(self.panel)))
        self.assertEqual(len(self.table), len(variants) * 4)
        self.assertEqual(len(self.tables["robustness_table"]), len(variants))

    def test_baseline_equals_main_regression(self):
        coefs, _, _ = regressions.window_models(self.panel, "car_m1_p1")
        main = coefs.query("model == 'full' and term == 'sue_x_dispersion'")["coef"].item()
        base = self.table.query("variant == 'Full model' and window == 'car_m1_p1'")
        self.assertAlmostEqual(base["sue_x_dispersion_coef"].item(), main)

    def test_splits_partition_the_baseline_sample(self):
        rows = self.table[self.table["window"] == "abret_0"].set_index("variant")["n"]
        baseline = regressions.prepare_sample(self.panel, "abret_0", regressions.MODELS["full"])
        self.assertEqual(rows["Full model"], len(baseline))
        zero = int((baseline["sue"] == 0).sum())
        self.assertGreater(zero, 0)
        self.assertEqual(rows["Positive SUE"] + rows["Negative SUE"] + zero, rows["Full model"])
        self.assertEqual(rows["Large firms"] + rows["Small firms"], rows["Full model"])
        self.assertEqual(rows["2005-2014"] + rows["2015-2025"], rows["Full model"])

    def test_rank_measures_are_bounded(self):
        panel = robustness.add_split_columns(self.panel)
        self.assertTrue(panel["dispersion_rank"].between(0, 1).all())
        self.assertTrue(panel["sue_rank"].between(-0.5, 0.5).all())

    def test_alternative_specifications_keep_the_generated_effect(self):
        for variant in ["Dispersion percentile rank", "No winsorization", "Firm-clustered errors"]:
            row = self.table.query("variant == @variant and window == 'abret_0'")
            self.assertGreater(row["sue_x_dispersion_t"].item(), 3, variant)


class DescriptiveTest(unittest.TestCase):
    def test_summary_on_synthetic_panel(self):
        panel, _ = synthetic(firms=60, quarters=8)
        raw = panel.assign(announcement_date=panel["announcement_date"].dt.strftime("%Y-%m-%d"))
        tables = descriptive.summarize(raw[["announcement_date", *descriptive.VARIABLES]])
        groups = tables["disagreement_groups"]
        self.assertEqual(groups["events"].sum(), panel["dispersion"].notna().sum())
        self.assertTrue((groups["dispersion_max"].iloc[:-1].to_numpy()
                         <= groups["dispersion_min"].iloc[1:].to_numpy()).all())
        self.assertEqual(tables["sample_coverage"]["events"].item(), len(panel))


class CommandLineTest(unittest.TestCase):
    def test_every_analysis_module_writes_a_new_directory(self):
        with tempfile.TemporaryDirectory() as temp:
            temp = Path(temp)
            panel, paths = synthetic_panel.make_synthetic(80, 12, 5)
            panel.to_csv(temp / "event_panel.csv", index=False)
            paths.to_csv(temp / "event_abnormal_returns.csv", index=False)
            commands = {
                "src.analysis.descriptive": [],
                "src.analysis.event_study": ["--paths", str(temp / "event_abnormal_returns.csv")],
                "src.analysis.portfolio_sorts": [],
                "src.analysis.regressions": [],
                "src.analysis.robustness": [],
            }
            for module, extra in commands.items():
                output = temp / module
                args = [sys.executable, "-W", "ignore", "-m", module, "--input",
                        str(temp / "event_panel.csv"), "--output-dir", str(output), *extra]
                result = subprocess.run(args, cwd=ROOT, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, f"{module}: {result.stderr}")
                self.assertTrue(any(output.glob("*.csv")), module)
                repeat = subprocess.run(args, cwd=ROOT, capture_output=True, text=True)
                self.assertEqual(repeat.returncode, 2, module)
                self.assertIn("already exists", repeat.stderr)


if __name__ == "__main__":
    unittest.main()