"""Command line entry: python -m capacity.cli --demo --out report/"""
from __future__ import annotations

import argparse
import sys

from capacity.data import load_csv, synthetic_series
from capacity.facts import build_facts
from capacity.forecast import forecast
from capacity.report import write_report
from capacity.summary import final_summary

WARN_PCT = 80.0
CRIT_PCT = 89.0
HORIZONS = (7, 30)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Daily storage capacity report")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--demo", action="store_true", help="use the seeded synthetic series")
    src.add_argument("--csv", help="CSV with columns date,used_bytes,total_bytes")
    parser.add_argument("--out", default="report", help="output folder (default: report)")
    parser.add_argument("--cluster", default="demo-cluster", help="name shown in the report")
    parser.add_argument("--seed", type=int, default=0, help="Monte Carlo seed")
    args = parser.parse_args(argv)

    series = synthetic_series() if args.demo else load_csv(args.csv)
    fc = forecast(series, thresholds=(WARN_PCT, CRIT_PCT), horizons=HORIZONS, seed=args.seed)
    facts = build_facts(
        fc, cluster=args.cluster, warn_pct=WARN_PCT, crit_pct=CRIT_PCT,
        short_days=HORIZONS[0], long_days=HORIZONS[1],
    )
    summary = final_summary(facts)
    html_path, json_path = write_report(series, fc, facts, summary, args.out)

    print(summary.text)
    print(f"summary source: {summary.source} ({summary.reason})")
    print(f"wrote {html_path} and {json_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
