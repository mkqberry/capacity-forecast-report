import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from capacity import cli
from capacity.data import TB, load_csv, synthetic_series
from capacity.facts import build_facts
from capacity.forecast import forecast
from capacity.report import write_report
from capacity.summary import final_summary


def no_llm(facts):
    return None


class ReportTest(unittest.TestCase):
    def test_html_and_json_are_written(self):
        series = synthetic_series()
        fc = forecast(series)
        facts = build_facts(fc)
        summary = final_summary(facts, llm=no_llm)
        with tempfile.TemporaryDirectory() as tmp:
            html_path, json_path = write_report(series, fc, facts, summary, Path(tmp) / "out")
            self.assertTrue(html_path.exists())
            html = html_path.read_text(encoding="utf-8")
            self.assertIn("<svg", html)
            self.assertIn("<polygon", html)  # forecast band
            self.assertIn(summary.text, html)
            self.assertNotIn("<script", html)
            self.assertNotIn("http", html)  # no external assets
            data = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(data["facts"]["used_pct"], facts["used_pct"])
            self.assertEqual(data["summary"]["source"], "template")

    def test_cli_with_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "cap.csv"
            series = synthetic_series(days=40)
            lines = ["date,used_bytes,total_bytes"] + [
                f"{d.isoformat()},{int(u)},{int(t)}"
                for d, u, t in zip(series.dates, series.used, series.total)
            ]
            csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            loaded = load_csv(csv_path)
            self.assertEqual(len(loaded), 40)
            self.assertAlmostEqual(loaded.used[-1] / TB, series.used[-1] / TB, places=6)

            out = Path(tmp) / "report"
            env = {k: v for k, v in os.environ.items() if not k.startswith("LLM_")}
            with mock.patch.dict(os.environ, env, clear=True), redirect_stdout(io.StringIO()) as buf:
                self.assertEqual(cli.main(["--csv", str(csv_path), "--out", str(out)]), 0)
            self.assertIn("summary source: template", buf.getvalue())
            self.assertTrue((out / "report.html").exists())
            self.assertTrue((out / "report.json").exists())


if __name__ == "__main__":
    unittest.main()
