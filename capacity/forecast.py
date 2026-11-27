"""Growth estimate and Monte Carlo threshold crossing probabilities."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

import numpy as np

from capacity.data import Series

MIN_HISTORY_DAYS = 14


@dataclass
class Crossing:
    threshold_pct: float
    horizon_days: int
    probability: float
    median_day: int | None  # days from last observation, None if no path crosses


@dataclass
class Forecast:
    status: str  # "ok" or "insufficient_history"
    last_date: date
    current_pct: float
    used_bytes: float
    total_bytes: float
    history_days: int
    window_days: int
    slope_bytes_per_day: float | None
    crossings: list[Crossing] = field(default_factory=list)
    # percentiles of used percent for day 1..max horizon
    band: dict[str, list[float]] = field(default_factory=dict)

    def crossing(self, threshold_pct: float, horizon_days: int) -> Crossing:
        for c in self.crossings:
            if c.threshold_pct == threshold_pct and c.horizon_days == horizon_days:
                return c
        raise KeyError((threshold_pct, horizon_days))


def theil_sen_slope(y: np.ndarray) -> float:
    """Median of all pairwise slopes; one cleanup day barely moves it."""
    y = np.asarray(y, dtype=float)
    if len(y) < 2:
        return 0.0
    i, j = np.triu_indices(len(y), k=1)
    return float(np.median((y[j] - y[i]) / (j - i)))


def _residuals(diffs: np.ndarray, slope: float) -> np.ndarray:
    """Daily changes around the trend, without one-off jumps such as cleanups."""
    res = diffs - slope
    mad = 1.4826 * np.median(np.abs(res - np.median(res)))
    if mad == 0:
        return res
    kept = res[np.abs(res - np.median(res)) <= 6 * mad]
    return kept if len(kept) else res


def forecast(
    series: Series,
    thresholds: tuple[float, ...] = (80.0, 89.0),
    horizons: tuple[int, ...] = (7, 30),
    window: int = 30,
    n_paths: int = 2000,
    seed: int = 0,
) -> Forecast:
    used_now = float(series.used[-1])
    total_now = float(series.total[-1])
    current_pct = 100.0 * used_now / total_now
    base = dict(
        last_date=series.dates[-1],
        current_pct=current_pct,
        used_bytes=used_now,
        total_bytes=total_now,
        history_days=len(series),
    )
    if len(series) < MIN_HISTORY_DAYS:
        return Forecast(status="insufficient_history", window_days=0, slope_bytes_per_day=None, **base)

    recent = series.used[-window:]
    slope = theil_sen_slope(recent)
    residuals = _residuals(np.diff(recent), slope)

    max_h = max(horizons)
    rng = np.random.default_rng(seed)
    steps = slope + rng.choice(residuals, size=(n_paths, max_h), replace=True)
    paths = np.clip(used_now + np.cumsum(steps, axis=1), 0.0, None)
    pct = 100.0 * paths / total_now

    crossings = []
    for thr in thresholds:
        for h in horizons:
            crossings.append(_crossing(pct[:, :h], current_pct, thr, h))

    band = {
        "p10": np.percentile(pct, 10, axis=0).round(3).tolist(),
        "p50": np.percentile(pct, 50, axis=0).round(3).tolist(),
        "p90": np.percentile(pct, 90, axis=0).round(3).tolist(),
    }
    return Forecast(
        status="ok",
        window_days=len(recent),
        slope_bytes_per_day=slope,
        crossings=crossings,
        band=band,
        **base,
    )


def _crossing(pct: np.ndarray, current_pct: float, thr: float, h: int) -> Crossing:
    if current_pct >= thr:
        return Crossing(thr, h, 1.0, 0)
    above = pct >= thr
    crossed = above.any(axis=1)
    if not crossed.any():
        return Crossing(thr, h, 0.0, None)
    first_day = above[crossed].argmax(axis=1) + 1
    return Crossing(thr, h, float(crossed.mean()), int(round(float(np.median(first_day)))))
