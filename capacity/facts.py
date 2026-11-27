"""Flat dict of facts, rounded exactly as they appear in the summary text."""
from __future__ import annotations

from datetime import timedelta

from capacity.data import TB
from capacity.forecast import Forecast

LEVELS = (("warn", "warning"), ("crit", "critical"))

# Number of decimals each numeric fact is shown with. Keys ending in _pct are percents.
DECIMALS = {
    "used_pct": 1,
    "free_pct": 1,
    "used_tb": 1,
    "free_tb": 1,
    "total_tb": 1,
    "growth_tb_per_day": 2,
}


def _whole(x: float) -> int | float:
    return int(x) if float(x).is_integer() else x


def build_facts(
    fc: Forecast,
    cluster: str = "demo-cluster",
    warn_pct: float = 80.0,
    crit_pct: float = 89.0,
    short_days: int = 7,
    long_days: int = 30,
) -> dict:
    used_tb = fc.used_bytes / TB
    total_tb = fc.total_bytes / TB
    facts: dict = {
        "cluster": cluster,
        "report_date": fc.last_date.isoformat(),
        "status": fc.status,
        "history_days": fc.history_days,
        "window_days": fc.window_days,
        "used_pct": round(fc.current_pct, 1),
        "free_pct": round(100.0 - fc.current_pct, 1),
        "used_tb": round(used_tb, 1),
        "free_tb": round(total_tb - used_tb, 1),
        "total_tb": round(total_tb, 1),
        "growth_tb_per_day": None,
        "warn_threshold_pct": _whole(warn_pct),
        "crit_threshold_pct": _whole(crit_pct),
        "short_horizon_days": short_days,
        "long_horizon_days": long_days,
    }
    if fc.status != "ok":
        return facts

    facts["growth_tb_per_day"] = round(fc.slope_bytes_per_day / TB, 2)
    for key, thr in (("warn", warn_pct), ("crit", crit_pct)):
        for h in (short_days, long_days):
            facts[f"p_{key}_{h}d_pct"] = round(100 * fc.crossing(thr, h).probability)
        # A median crossing date is only shown when crossing is more likely than not.
        long = fc.crossing(thr, long_days)
        likely = long.median_day is not None and long.probability >= 0.5
        facts[f"{key}_median_days"] = long.median_day if likely else None
        facts[f"{key}_median_date"] = (
            (fc.last_date + timedelta(days=long.median_day)).isoformat() if likely else None
        )
    return facts


def fmt(facts: dict, key: str) -> str:
    """Format a fact the same way every time it is shown."""
    value = facts[key]
    decimals = DECIMALS.get(key)
    if decimals is None:
        return str(value)
    return f"{value:,.{decimals}f}"
