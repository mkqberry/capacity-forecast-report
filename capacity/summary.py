"""Summary text: a plain template, an optional model phrasing, and the number check between them."""
from __future__ import annotations

import json
import os
import re
import urllib.request
from dataclasses import dataclass, field
from typing import Callable

from capacity.facts import LEVELS, fmt

SYSTEM_PROMPT = (
    "You write a short status summary for a daily storage capacity report. "
    "Use only the facts in the JSON you are given. Copy numbers exactly as given, "
    "or round them to fewer decimals. Do not calculate new numbers. "
    "Write dates as YYYY-MM-DD. Values that are null are unknown; do not mention them. "
    "Write two to four plain sentences, no lists, no markdown."
)

DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
# 1,234.5  or  1234.5  or  80%  (sign is ignored: direction is phrasing, not a number)
NUM_RE = re.compile(r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?")


@dataclass
class Verification:
    ok: bool
    checked: list[str] = field(default_factory=list)
    unmatched: list[str] = field(default_factory=list)


@dataclass
class Summary:
    text: str
    source: str  # "llm" or "template"
    reason: str


def template_summary(facts: dict) -> str:
    head = (
        f"{facts['cluster']} is {fmt(facts, 'used_pct')}% full on {facts['report_date']} "
        f"({fmt(facts, 'used_tb')} TB used of {fmt(facts, 'total_tb')} TB, "
        f"{fmt(facts, 'free_tb')} TB free)."
    )
    if facts["status"] != "ok":
        return (
            f"{head} Only {facts['history_days']} days of history are available, "
            "so no forecast was made."
        )

    growth = facts["growth_tb_per_day"]
    window = facts["window_days"]
    if growth > 0:
        trend = f"Usage grew by about {fmt(facts, 'growth_tb_per_day')} TB per day over the last {window} days."
    elif growth < 0:
        trend = f"Usage shrank by about {abs(growth):.2f} TB per day over the last {window} days."
    else:
        trend = f"Usage was flat over the last {window} days."

    parts = [head, trend]
    s, l = facts["short_horizon_days"], facts["long_horizon_days"]
    for key, name in LEVELS:
        thr = facts[f"{key}_threshold_pct"]
        if facts[f"{key}_median_days"] == 0:
            parts.append(f"It is already above the {thr}% {name} level.")
            continue
        line = (
            f"Chance of crossing the {thr}% {name} level: "
            f"{facts[f'p_{key}_{s}d_pct']}% within {s} days, "
            f"{facts[f'p_{key}_{l}d_pct']}% within {l} days"
        )
        if facts[f"{key}_median_date"]:
            line += f", most likely around {facts[f'{key}_median_date']}"
        parts.append(line + ".")
    return " ".join(parts)


def build_messages(facts: dict) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": json.dumps(facts, indent=2)},
    ]


def llm_summary(facts: dict, timeout: float = 30.0) -> str | None:
    """Ask an OpenAI-compatible endpoint to phrase the facts. None when not configured."""
    base = os.environ.get("LLM_BASE_URL")
    key = os.environ.get("LLM_API_KEY")
    model = os.environ.get("LLM_MODEL")
    if not (base and key and model):
        return None
    body = {"model": model, "temperature": 0, "messages": build_messages(facts)}
    req = urllib.request.Request(
        base.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.load(resp)
    return data["choices"][0]["message"]["content"].strip()


def _parse(token: str) -> tuple[float, int, bool]:
    is_pct = token.endswith("%")
    raw = token.rstrip("%").replace(",", "")
    decimals = len(raw.split(".")[1]) if "." in raw else 0
    return float(raw), decimals, is_pct


def verify_numbers(text: str, facts: dict) -> Verification:
    """Every number in the text must equal a fact, allowing only the rounding the text shows.

    "72%" matches a fact of 72.4 (within 0.5), "72.4%" matches 72.4 (within 0.05),
    "72.41%" does not. A number with % must match a fact whose key ends in _pct.
    """
    result = Verification(ok=True)

    known_dates = {v for v in facts.values() if isinstance(v, str) and DATE_RE.fullmatch(v)}
    for d in DATE_RE.findall(text):
        result.checked.append(d)
        if d not in known_dates:
            result.unmatched.append(d)
    text = DATE_RE.sub(" ", text)

    # Names such as a cluster called "store-02" are facts too, not numbers to check.
    for v in facts.values():
        if isinstance(v, str) and any(ch.isdigit() for ch in v) and not DATE_RE.fullmatch(v):
            text = text.replace(v, " ")

    numeric = {
        k: abs(float(v))
        for k, v in facts.items()
        if isinstance(v, (int, float)) and not isinstance(v, bool)
    }
    for token in NUM_RE.findall(text):
        result.checked.append(token)
        value, decimals, is_pct = _parse(token)
        tol = 0.5 * 10**-decimals + 1e-9
        pool = [v for k, v in numeric.items() if k.endswith("_pct")] if is_pct else numeric.values()
        if not any(abs(value - v) <= tol for v in pool):
            result.unmatched.append(token)

    result.ok = not result.unmatched
    return result


def final_summary(
    facts: dict, llm: Callable[[dict], str | None] = llm_summary
) -> Summary:
    """Use the model text only if every number in it checks out, otherwise the template."""
    try:
        text = llm(facts)
    except Exception as exc:  # network, HTTP or response shape errors
        return Summary(template_summary(facts), "template", f"llm error: {type(exc).__name__}")
    if not text:
        return Summary(template_summary(facts), "template", "llm not configured")
    check = verify_numbers(text, facts)
    if not check.ok:
        return Summary(
            template_summary(facts),
            "template",
            "llm text rejected, numbers not in facts: " + ", ".join(check.unmatched),
        )
    return Summary(text, "llm", f"llm text accepted, {len(check.checked)} numbers checked")
