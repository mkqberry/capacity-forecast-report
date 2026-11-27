"""Daily capacity series: seeded synthetic data and a CSV loader."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np

TB = 10**12  # decimal terabyte, as storage vendors report it


@dataclass(frozen=True)
class Series:
    """One row per day: used and total capacity in bytes."""

    dates: list[date]
    used: np.ndarray
    total: np.ndarray

    def __post_init__(self) -> None:
        if not (len(self.dates) == len(self.used) == len(self.total)):
            raise ValueError("dates, used and total must have the same length")
        if len(self.dates) == 0:
            raise ValueError("series is empty")
        if np.any(self.total <= 0):
            raise ValueError("total capacity must be positive")

    def __len__(self) -> int:
        return len(self.dates)

    @property
    def pct(self) -> np.ndarray:
        return 100.0 * self.used / self.total


def synthetic_series(
    days: int = 180,
    end: date = date(2026, 11, 27),
    total_tb: float = 400.0,
    start_tb: float = 174.0,
    growth_tb: float = 0.85,
    noise_tb: float = 0.35,
    cleanup_day: int = 135,
    cleanup_tb: float = 14.0,
    seed: int = 7,
) -> Series:
    """Linear growth, slower on weekends, gaussian noise and one cleanup drop."""
    rng = np.random.default_rng(seed)
    dates = [end - timedelta(days=days - 1 - i) for i in range(days)]
    weekday_factor = np.array([1.15 if d.weekday() < 5 else 0.6 for d in dates])
    steps = growth_tb * weekday_factor + rng.normal(0.0, noise_tb, days)
    steps[0] = 0.0
    if 0 < cleanup_day < days:
        steps[cleanup_day] -= cleanup_tb
    used_tb = np.clip(start_tb + np.cumsum(steps), 0.0, total_tb)
    return Series(dates, used_tb * TB, np.full(days, total_tb * TB))


def load_csv(path: str | Path) -> Series:
    """Read a CSV with header date,used_bytes,total_bytes (ISO dates)."""
    rows = []
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        missing = {"date", "used_bytes", "total_bytes"} - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"CSV is missing columns: {sorted(missing)}")
        for row in reader:
            rows.append(
                (
                    date.fromisoformat(row["date"].strip()),
                    float(row["used_bytes"]),
                    float(row["total_bytes"]),
                )
            )
    rows.sort(key=lambda r: r[0])
    return Series(
        [r[0] for r in rows],
        np.array([r[1] for r in rows]),
        np.array([r[2] for r in rows]),
    )
