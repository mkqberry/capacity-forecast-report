# capacity-forecast-report

A daily storage capacity report for one cluster. It says how full the cluster is,
gives the probability of crossing the warning (80%) and critical (89%) levels
within 7 and 30 days, and adds a short text summary that a language model may
phrase. All data in this repo is synthetic.

## Why

Storage fills up slowly and then becomes urgent. A daily report with a percent
and a trend line is easy to ignore, while "92% chance of passing 80% within 30
days" is something a team can plan around. A language model makes the summary
read well, but a report that states a wrong number is worse than no summary, so
the model is never trusted with numbers.

## How it works

```
daily used/total (CSV or synthetic)
        |
        v
forecast.py   Theil-Sen slope over the last 30 days
              + 2000 Monte Carlo paths that resample recent daily changes
              -> P(cross 80% / 89%) within 7 / 30 days, median crossing day
        |
        v
facts.py      flat dict, every value rounded as it will be shown
        |
        +--> template_summary(facts)          always available
        +--> llm_summary(facts)               only if LLM_* env vars are set
                  |
                  v
             verify_numbers(text, facts)  -- any mismatch --> use the template
        |
        v
report.py     report.html (inline CSS + SVG chart) and report.json
```

**The model phrases, the code decides the numbers.** The model gets the facts
dict and is asked to write two to four sentences. Before its text is used,
`verify_numbers` pulls every number out of it (decimals, percents, thousands
separators, ISO dates) and checks each one against the facts:

- `72%` or `72.4%` match a fact of 72.4; `72.41%` and `73%` do not.
  The allowed difference is half of the last digit the text shows.
- A number with `%` must match a percent fact, so "a 30% chance" fails even
  though 30 is a fact (the horizon in days).
- A date must be one of the date facts.

If one number fails, the whole model text is dropped and the template is used.
The report and the JSON record which one was used and why
(`llm not configured`, `llm error: ...`, `llm text rejected, numbers not in facts: 12`).
The check does not prove that a correct number is attached to the right label;
it only guarantees that no number appears that the code did not compute.

Template summary for the demo data:

```
demo-cluster is 75.1% full on 2026-11-27 (300.5 TB used of 400.0 TB, 99.5 TB free).
Usage grew by about 0.75 TB per day over the last 30 days. Chance of crossing the
80% warning level: 0% within 7 days, 92% within 30 days, most likely around
2026-12-23. Chance of crossing the 89% critical level: 0% within 7 days, 0% within
30 days.
```

Forecast details:

- The slope is the median of all pairwise slopes in the window, so one cleanup
  day does not drag it down. One-off jumps are also removed from the resampled
  daily changes (more than 6 MAD from the median).
- Already above a threshold gives probability 1.0 and crossing day 0.
- Shrinking usage still runs the simulation; probabilities come out near 0.
- With fewer than 14 days of history no forecast is made and the summary says so.
- TB means 10^12 bytes. Runs are seeded, so the same input gives the same report.

## How to run

Python 3.11 with numpy.

```
python -m capacity.cli --demo --out report/
python -m capacity.cli --csv capacity.csv --out report/
```

The CSV has one row per day: `date,used_bytes,total_bytes` with ISO dates.

To let a model phrase the summary, set all three variables for an
OpenAI-compatible chat completions endpoint (`<base>/chat/completions`):

```
export LLM_BASE_URL=https://llm.example.com/v1
export LLM_API_KEY=...
export LLM_MODEL=some-model
```

Without them no request is made and the template is used.

## Tests

```
python -m unittest discover -s tests -v
```

They cover forecast sanity, `verify_numbers` on rounded, invented and falsely
precise numbers, the fallback in `final_summary` with a fake model function
(no network), and the HTML and JSON output.

## Project layout

```
capacity/
  data.py       synthetic series and CSV loader
  forecast.py   Theil-Sen slope, Monte Carlo crossing probabilities
  facts.py      rounded facts dict and formatting
  summary.py    template, model call, number check, final choice
  report.py     HTML with inline SVG chart, JSON
  cli.py        command line entry
tests/          unittest suites
```
