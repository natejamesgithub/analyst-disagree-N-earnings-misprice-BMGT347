import unittest
import numpy as np
import pandas as pd
from src.features.abnormal_returns import abnormal, event_paths, returns_window
from src.features.analyst_dispersion import forecast_summary
from src.features.earnings_surprise import standardized_surprise


class EarningsSurpriseTest(unittest.TestCase):
    def test_price_scaled_forecast_error(self):
        self.assertAlmostEqual(standardized_surprise(1.4, 1.1, 20), 0.015)
        self.assertAlmostEqual(standardized_surprise(0.9, 1.1, 20), -0.01)
        self.assertEqual(standardized_surprise(1.1, 1.1, 20), 0)

    def test_invalid_price_is_missing(self):
        for price in (0, -5, np.nan, np.inf):
            self.assertTrue(np.isnan(standardized_surprise(1.4, 1.1, price)), price)


class DispersionTest(unittest.TestCase):
    def test_consensus_dispersion_and_coverage(self):
        result = forecast_summary(pd.Series([1.0, 1.2, 1.4]), price=20, consensus_floor=0.01)
        self.assertAlmostEqual(result["consensus_eps"], 1.2)
        self.assertAlmostEqual(result["forecast_std_eps"], 0.2)  # sample SD, ddof=1
        self.assertEqual(result["analyst_count"], 3)
        self.assertAlmostEqual(result["dispersion"], 0.2 / 1.2)
        self.assertAlmostEqual(result["dispersion_price"], 0.2 / 20)

    def test_negative_consensus_uses_absolute_value(self):
        result = forecast_summary(pd.Series([-1.0, -1.2, -1.4]), price=20, consensus_floor=0.01)
        self.assertAlmostEqual(result["dispersion"], 0.2 / 1.2)

    def test_small_consensus_and_missing_price_leave_scaled_measures_missing(self):
        result = forecast_summary(pd.Series([0.004, -0.002]), price=np.nan, consensus_floor=0.01)
        self.assertTrue(np.isnan(result["dispersion"]))
        self.assertTrue(np.isnan(result["dispersion_price"]))
        self.assertGreater(result["forecast_std_eps"], 0)

    def test_single_forecast_has_no_sample_dispersion(self):
        result = forecast_summary(pd.Series([1.0]), price=10, consensus_floor=0.01)
        self.assertEqual(result["analyst_count"], 1)
        self.assertTrue(np.isnan(result["forecast_std_eps"]))
        self.assertTrue(np.isnan(result["dispersion"]))

    def test_missing_forecasts_do_not_count_as_coverage(self):
        result = forecast_summary(pd.Series([1.0, np.nan, 1.2]), price=10, consensus_floor=0.01)
        self.assertEqual(result["analyst_count"], 2)
        self.assertAlmostEqual(result["consensus_eps"], 1.1)


def calendar(n=10):
    dates = pd.bdate_range("2023-01-02", periods=n)
    market = pd.DataFrame({"date": dates, "vwretd": np.linspace(0.001, 0.010, n)})
    stock = pd.DataFrame({"date": dates, "permno": 1, "total_return": np.linspace(0.01, 0.10, n)})
    return market, stock


class AbnormalReturnTest(unittest.TestCase):
    def setUp(self):
        self.market, self.stock = calendar()
        self.indexed_market = self.market.set_index("date")
        self.indexed_stock = self.stock.set_index("date")

    def test_window_sum_matches_hand_calculation(self):
        expected = (self.stock["total_return"] - self.market["vwretd"]).iloc[2:5].sum()
        self.assertAlmostEqual(abnormal(self.indexed_stock, self.indexed_market, 2, 4), expected)

    def test_single_day_window(self):
        self.assertAlmostEqual(abnormal(self.indexed_stock, self.indexed_market, 0, 0), 0.01 - 0.001)

    def test_window_outside_calendar_or_reversed_is_missing(self):
        self.assertTrue(np.isnan(abnormal(self.indexed_stock, self.indexed_market, -1, 2)))
        self.assertTrue(np.isnan(abnormal(self.indexed_stock, self.indexed_market, 8, 10)))
        self.assertIsNone(returns_window(self.indexed_stock, self.indexed_market, 5, 4))

    def test_missing_stock_return_invalidates_only_overlapping_windows(self):
        stock = self.indexed_stock.drop(self.market["date"].iloc[3])
        self.assertTrue(np.isnan(abnormal(stock, self.indexed_market, 2, 4)))
        self.assertFalse(np.isnan(abnormal(stock, self.indexed_market, 4, 6)))

    def test_missing_market_return_invalidates_window(self):
        market = self.indexed_market.copy()
        market.iloc[3, market.columns.get_loc("vwretd")] = np.nan
        self.assertTrue(np.isnan(abnormal(self.indexed_stock, market, 2, 4)))


class EventPathTest(unittest.TestCase):
    def setUp(self):
        self.market, self.stock = calendar(10)
        self.events = pd.DataFrame({
            "permno": [1], "pends": ["2022-12-31"], "event_date": [self.market["date"].iloc[4]],
        })

    def test_complete_path_matches_window_sum(self):
        paths = event_paths(self.events, self.stock, self.market, first=-1, last=3)
        self.assertEqual(paths["day"].tolist(), [-1, 0, 1, 2, 3])
        market = self.market.set_index("date")
        stock = self.stock.set_index("date")
        self.assertAlmostEqual(paths["abret"].sum(), abnormal(stock, market, 3, 7))
        self.assertAlmostEqual(paths.loc[paths["day"] == 0, "abret"].item(), 0.05 - 0.005)

    def test_path_truncates_at_calendar_end_and_skips_missing_returns(self):
        stock = self.stock.drop(index=5)  # the day +1 session
        paths = event_paths(self.events, stock, self.market, first=-1, last=10)
        self.assertNotIn(1, paths["day"].tolist())
        self.assertEqual(paths["day"].max(), 5)  # last session in the 10-day calendar

    def test_event_off_calendar_is_rejected(self):
        events = self.events.assign(event_date=pd.Timestamp("2023-01-07"))  # a Saturday
        with self.assertRaisesRegex(ValueError, "market session"):
            event_paths(events, self.stock, self.market)

    def test_empty_events(self):
        paths = event_paths(self.events.iloc[:0], self.stock, self.market)
        self.assertTrue(paths.empty)
        self.assertIn("abret", paths.columns)


if __name__ == "__main__":
    unittest.main()