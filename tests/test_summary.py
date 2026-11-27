import os
import unittest
from unittest import mock

from capacity.data import synthetic_series
from capacity.facts import build_facts
from capacity.forecast import forecast
from capacity.summary import final_summary, llm_summary, template_summary, verify_numbers
from helpers import linear_series

FACTS = {
    "cluster": "store-02",
    "report_date": "2026-11-27",
    "status": "ok",
    "used_pct": 72.4,
    "used_tb": 1234.5,
    "total_tb": 1705.0,
    "growth_tb_per_day": 0.87,
    "warn_threshold_pct": 80,
    "p_warn_30d_pct": 64,
    "long_horizon_days": 30,
    "warn_median_date": "2026-12-19",
}


class VerifyNumbersTest(unittest.TestCase):
    def test_accepts_exact_and_rounded_numbers(self):
        text = (
            "store-02 is 72.4% full (1,234.5 TB of 1,705 TB) on 2026-11-27. "
            "It grows about 0.9 TB a day, so there is a 64% chance of reaching 80% "
            "within 30 days, most likely around 2026-12-19. That is roughly 72% used today."
        )
        result = verify_numbers(text, FACTS)
        self.assertTrue(result.ok, result.unmatched)

    def test_catches_invented_number(self):
        result = verify_numbers("Usage is 72.4% and will hit 80% in 12 days.", FACTS)
        self.assertFalse(result.ok)
        self.assertEqual(result.unmatched, ["12"])

    def test_catches_false_precision_and_wrong_rounding(self):
        self.assertFalse(verify_numbers("Usage is 72.41%.", FACTS).ok)
        self.assertFalse(verify_numbers("Usage is 73%.", FACTS).ok)

    def test_percent_must_match_a_percent_fact(self):
        # 30 is a fact, but only as a number of days
        self.assertTrue(verify_numbers("within 30 days", FACTS).ok)
        self.assertFalse(verify_numbers("a 30% chance", FACTS).ok)

    def test_catches_unknown_date(self):
        result = verify_numbers("Warning expected around 2026-12-20.", FACTS)
        self.assertEqual(result.unmatched, ["2026-12-20"])

    def test_cluster_name_digits_are_not_checked(self):
        self.assertTrue(verify_numbers("store-02 is fine.", FACTS).ok)


class FinalSummaryTest(unittest.TestCase):
    def setUp(self):
        self.facts = build_facts(forecast(synthetic_series()))

    def test_template_passes_its_own_check(self):
        for series in (
            synthetic_series(),
            linear_series(start_pct=85, growth_tb=0.2),
            linear_series(start_pct=85, growth_tb=-0.3),
            linear_series(start_pct=50, growth_tb=0.5, days=5),
        ):
            facts = build_facts(forecast(series))
            text = template_summary(facts)
            self.assertTrue(verify_numbers(text, facts).ok, text)

    def test_falls_back_when_model_invents_a_number(self):
        def fake_llm(facts):
            return f"The cluster is {facts['used_pct']}% full and will be critical in 9 days."

        result = final_summary(self.facts, llm=fake_llm)
        self.assertEqual(result.source, "template")
        self.assertEqual(result.text, template_summary(self.facts))
        self.assertIn("9", result.reason)

    def test_uses_model_text_when_numbers_check_out(self):
        def fake_llm(facts):
            return (
                f"The cluster is about {round(facts['used_pct'])}% full, with a "
                f"{facts['p_warn_30d_pct']}% chance of passing {facts['warn_threshold_pct']}% "
                f"in the next {facts['long_horizon_days']} days."
            )

        result = final_summary(self.facts, llm=fake_llm)
        self.assertEqual(result.source, "llm")
        self.assertEqual(result.text, fake_llm(self.facts))

    def test_falls_back_when_model_errors(self):
        def broken_llm(facts):
            raise TimeoutError("no answer")

        result = final_summary(self.facts, llm=broken_llm)
        self.assertEqual(result.source, "template")
        self.assertIn("TimeoutError", result.reason)

    def test_llm_not_called_without_env(self):
        env = {k: v for k, v in os.environ.items() if not k.startswith("LLM_")}
        with mock.patch.dict(os.environ, env, clear=True):
            with mock.patch("urllib.request.urlopen") as urlopen:
                self.assertIsNone(llm_summary(self.facts))
                urlopen.assert_not_called()
            result = final_summary(self.facts)
        self.assertEqual(result.source, "template")
        self.assertEqual(result.reason, "llm not configured")


if __name__ == "__main__":
    unittest.main()
