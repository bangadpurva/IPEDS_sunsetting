"""Compare program completion trends with projected job growth on the same scale.

IPEDS gives a 5-year change in completions (2019 to 2024). BLS gives a 10-year
projected change in employment (2024 to 2034). Comparing the two raw percentages,
or dividing their gap by a pooled standard deviation as the earlier "Cohen's d" did,
mixes two time horizons and is not an effect size. Converting both to an average
annual rate puts them on the same scale, and the gap is then read in percentage
points per year.
"""
from __future__ import annotations

import math

PROGRAM_YEARS = 5
PROJECTION_YEARS = 10
IN_STEP_POINTS = 2.0  # |annual gap| below this counts as moving in step

IN_STEP = "In step"
FASTER = "Programs growing faster than jobs"
SLOWER = "Programs growing slower than jobs"
NO_DATA = "Not enough data"
LABELS = (IN_STEP, FASTER, SLOWER, NO_DATA)


def _number(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def annual_rate(total_pct, years: int) -> float | None:
    """Average annual growth rate, in percent, for a total change over `years`."""
    total = _number(total_pct)
    if total is None or total <= -100 or years <= 0:
        return None
    return ((1 + total / 100) ** (1 / years) - 1) * 100


def alignment(program_pct, jobs_pct, program_years: int = PROGRAM_YEARS, jobs_years: int = PROJECTION_YEARS) -> dict:
    program_rate = annual_rate(program_pct, program_years)
    jobs_rate = annual_rate(jobs_pct, jobs_years)
    if program_rate is None or jobs_rate is None:
        rounded = lambda v: None if v is None else round(v, 2)
        return {"program_annual_pct": rounded(program_rate), "jobs_annual_pct": rounded(jobs_rate), "annual_gap_points": None, "alignment": NO_DATA}
    gap = program_rate - jobs_rate
    label = IN_STEP if abs(gap) < IN_STEP_POINTS else FASTER if gap > 0 else SLOWER
    return {
        "program_annual_pct": round(program_rate, 2),
        "jobs_annual_pct": round(jobs_rate, 2),
        "annual_gap_points": round(gap, 2),
        "alignment": label,
    }


MIN_LAG_POINTS = 5


def lag_label(r, p, n) -> str:
    """Describe a same-year correlation honestly given very few yearly points."""
    r, p = _number(r), _number(p)
    if r is None or p is None or not n or n < MIN_LAG_POINTS:
        return "Not enough years to tell"
    if p < 0.05 and r > 0:
        return "Moves with jobs"
    if p < 0.05 and r < 0:
        return "Moves against jobs"
    return "No clear link"
