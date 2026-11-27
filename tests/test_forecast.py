import unittest

import numpy as np

from capacity.data import synthetic_series
from capacity.forecast import forecast, theil_sen_slope
from helpers import linear_series


class TheilSenTest(unittest.TestCase):
    def test_recovers_slope_despite_one_drop(self):
        y = 2.0 * np.arange(30, dtype=float)
        y[20:] -= 25.0  # cleanup day
        self.assertAlmostEqual(theil_sen_slope(y), 2.0, places=6)


class ForecastTest(unittest.TestCase):
    def test_faster_growth_gives_higher_probability(self):
        # 100 TB cluster at 70%: warning is 10 TB away
        slow = forecast(linear_series(start_pct=60, growth_tb=0.15, days=60))
        fast = forecast(linear_series(start_pct=40, growth_tb=0.5, days=60))
        self.assertAlmostEqual(slow.current_pct, fast.current_pct, delta=2)
        p_slow = slow.crossing(80.0, 30).probability
        p_fast = fast.crossing(80.0, 30).probability
        self.assertGreater(p_fast, p_slow)
        self.assertGreater(p_fast, 0.9)

    def test_probability_grows_with_horizon(self):
        fc = forecast(linear_series(start_pct=50, growth_tb=0.3, days=90))
        self.assertLessEqual(fc.crossing(80.0, 7).probability, fc.crossing(80.0, 30).probability)

    def test_already_above_threshold_is_certain(self):
        fc = forecast(linear_series(start_pct=82, growth_tb=0.05, days=60))
        self.assertGreater(fc.current_pct, 80)
        for h in (7, 30):
            c = fc.crossing(80.0, h)
            self.assertEqual(c.probability, 1.0)
            self.assertEqual(c.median_day, 0)

    def test_shrinking_series_gives_about_zero(self):
        fc = forecast(linear_series(start_pct=85, growth_tb=-0.3, days=60))
        self.assertLess(fc.slope_bytes_per_day, 0)
        self.assertLess(fc.crossing(80.0, 30).probability, 0.01)
        self.assertLess(fc.crossing(89.0, 30).probability, 0.01)

    def test_too_little_history(self):
        fc = forecast(linear_series(start_pct=50, growth_tb=0.5, days=5))
        self.assertEqual(fc.status, "insufficient_history")
        self.assertEqual(fc.crossings, [])
        self.assertIsNone(fc.slope_bytes_per_day)

    def test_seeded_and_repeatable(self):
        s = synthetic_series()
        a = forecast(s, seed=3)
        b = forecast(s, seed=3)
        self.assertEqual(a.crossing(80.0, 30).probability, b.crossing(80.0, 30).probability)
        self.assertEqual(a.band, b.band)

    def test_band_is_ordered(self):
        fc = forecast(synthetic_series())
        for lo, mid, hi in zip(fc.band["p10"], fc.band["p50"], fc.band["p90"]):
            self.assertLessEqual(lo, mid)
            self.assertLessEqual(mid, hi)


if __name__ == "__main__":
    unittest.main()
