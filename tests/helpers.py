from datetime import date, timedelta

import numpy as np

from capacity.data import TB, Series


def linear_series(
    start_pct: float,
    growth_tb: float,
    days: int = 90,
    total_tb: float = 100.0,
    noise_tb: float = 0.2,
    seed: int = 1,
) -> Series:
    rng = np.random.default_rng(seed)
    start_tb = total_tb * start_pct / 100
    steps = growth_tb + rng.normal(0.0, noise_tb, days)
    steps[0] = 0.0
    used_tb = np.clip(start_tb + np.cumsum(steps), 0.0, total_tb)
    dates = [date(2026, 1, 1) + timedelta(days=i) for i in range(days)]
    return Series(dates, used_tb * TB, np.full(days, total_tb * TB))
