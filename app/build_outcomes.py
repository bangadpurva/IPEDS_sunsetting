"""Build real graduate outcomes from College Scorecard field-of-study data.

College Scorecard publishes, for each institution x 4-digit CIP x credential, the median
earnings of graduates one year after completing and their median debt. This script
1) aggregates those to ViaScope's CIP2 x credential level and to the institutions shown
   in the college tab, writing site/public/data/outcomes.json, and
2) checks how well ViaScope's signals line up with those real outcomes, writing
   docs/OUTCOME_CHECK.md.

Usage:
    python app/build_outcomes.py --csv Most-Recent-Cohorts-Field-of-Study.csv
    python app/build_outcomes.py --url <download link>   # the "Most Recent Data by Field of Study" zip
"""
from __future__ import annotations

import argparse
import io
import json
import math
import re
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "site" / "public" / "data"
OUTCOMES = DATA / "outcomes.json"
REPORT = ROOT / "docs" / "OUTCOME_CHECK.md"
DATA_PAGE = "https://collegescorecard.ed.gov/data/"

CREDENTIALS = {
    1: "Award < Bachelor's",
    2: "Associate's degree",
    3: "Bachelor's degree",
    4: "Postbaccalaureate certificate",
    5: "Master's degree",
    7: "First professional degree",
    8: "Graduate/Professional certificate (other)",
}
EARNINGS_COLUMNS = ["EARN_MDN_1YR", "EARN_MDN_HI_1YR"]
EARNINGS_COUNT_COLUMNS = ["EARN_COUNT_WNE_1YR", "EARN_COUNT_WNE_HI_1YR", "IPEDSCOUNT2", "IPEDSCOUNT1"]
DEBT_COLUMNS = ["DEBT_ALL_STGP_EVAL_MDN", "DEBT_ALL_STGP_ANY_MDN", "DEBT_ALL_PP_EVAL_MDN", "DEBT_ALL_PP_ANY_MDN"]


def _first(columns, candidates):
    for name in candidates:
        if name in columns:
            return name
    return None


def find_download_url() -> str:
    request = urllib.request.Request(DATA_PAGE, headers={"User-Agent": "viascope-data-build"})
    html = urllib.request.urlopen(request, timeout=60).read().decode("utf-8", "replace")
    links = re.findall(r'href="([^"]+\.zip)"', html, flags=re.IGNORECASE)
    for link in links:
        if re.search(r"field.?of.?study", link, flags=re.IGNORECASE) and "most-recent" in link.lower():
            return urllib.request.urljoin(DATA_PAGE, link)
    raise SystemExit(f"Could not find the field-of-study download on {DATA_PAGE}; pass --csv or --url instead.")


def read_field_of_study(csv: Path | None, url: str | None) -> tuple[pd.DataFrame, str]:
    if csv:
        return pd.read_csv(csv, dtype=str, low_memory=False), csv.name
    url = url or find_download_url()
    request = urllib.request.Request(url, headers={"User-Agent": "viascope-data-build"})
    payload = urllib.request.urlopen(request, timeout=300).read()
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        name = next(n for n in archive.namelist() if n.lower().endswith(".csv") and "field" in n.lower())
        with archive.open(name) as handle:
            return pd.read_csv(handle, dtype=str, low_memory=False), f"{url} ({name})"


def _num(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")  # 'PrivacySuppressed' and 'NULL' become NaN


def weighted_median(values: pd.Series, weights: pd.Series) -> float | None:
    frame = pd.DataFrame({"v": values, "w": weights}).dropna()
    frame = frame[frame["w"] > 0]
    if frame.empty:
        return None
    frame = frame.sort_values("v")
    cumulative = frame["w"].cumsum()
    return float(frame.loc[cumulative >= frame["w"].sum() / 2, "v"].iloc[0])


def build(fos: pd.DataFrame, source: str) -> dict:
    columns = set(fos.columns)
    earn_col = _first(columns, EARNINGS_COLUMNS)
    count_col = _first(columns, EARNINGS_COUNT_COLUMNS)
    debt_col = _first(columns, DEBT_COLUMNS)
    if not earn_col:
        raise SystemExit(f"No one-year earnings column found; looked for {EARNINGS_COLUMNS}.")
    frame = pd.DataFrame({
        "unitid": fos["UNITID"].str.strip(),
        "cip2": _num(fos["CIPCODE"].str.strip().str[:2]),
        "credlev": _num(fos["CREDLEV"]),
        "earnings": _num(fos[earn_col]),
        "debt": _num(fos[debt_col]) if debt_col else float("nan"),
        "weight": _num(fos[count_col]).fillna(1) if count_col else 1,
    })
    frame = frame[frame["credlev"].isin(CREDENTIALS)].copy()
    frame["credential"] = frame["credlev"].map(CREDENTIALS)
    frame["cip2"] = frame["cip2"].astype("Int64")

    by_field = {}
    for (cip2, credential), group in frame.groupby(["cip2", "credential"]):
        reported = group.dropna(subset=["earnings"])
        if len(reported) < 3:
            continue
        by_field[f"{int(cip2)}|{credential}"] = {
            "median_earnings_1yr": round(weighted_median(reported["earnings"], reported["weight"])),
            "median_debt": (round(weighted_median(group["debt"], group["weight"])) if group["debt"].notna().any() else None),
            "programs_reporting": int(len(reported)),
        }

    trends = json.loads((DATA / "dimensions.json").read_text(encoding="utf-8"))["institution_trends"]
    wanted = {(str(t["unitid"]), int(t["cip2"])) for t in trends}
    by_school = {}
    for row in frame.dropna(subset=["earnings"]).itertuples():
        key = (row.unitid, int(row.cip2))
        if key not in wanted:
            continue
        by_school.setdefault(f"{row.unitid}|{int(row.cip2)}", []).append({
            "credential": row.credential,
            "median_earnings_1yr": int(row.earnings),
            "median_debt": None if math.isnan(row.debt) else int(row.debt),
        })
    return {
        "source": "College Scorecard, field-of-study data (median earnings one year after completion; median debt at graduation)",
        "file": source,
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "columns_used": {"earnings": earn_col, "weight": count_col, "debt": debt_col},
        "note": "Field figures are the median of program medians, weighted by graduates with earnings; programs with suppressed earnings are left out.",
        "by_field": by_field,
        "by_school": by_school,
    }


def viascope_score(program: dict) -> float:
    growth = max(-10.0, min(20.0, program.get("bls_occupational_growth") or 0))
    momentum = max(-50.0, min(80.0, program.get("program_net_pct_change") or 0))
    openings = math.log10(max(1.0, program.get("bls_annual_openings_mapped") or 1))
    return max(1.0, min(99.0, round(55 + growth * 1.3 + momentum * 0.16 + openings * 3)))


def check(outcomes: dict) -> str:
    programs = json.loads((DATA / "programs.json").read_text(encoding="utf-8"))["programs"]
    rows = []
    for program in programs:
        if program["cip2"] == 99:
            continue
        found = outcomes["by_field"].get(f"{program['cip2']}|{program['awlevel_name']}")
        if not found:
            continue
        rows.append({
            "field": program["cip2_name"], "credential": program["awlevel_name"],
            "score": viascope_score(program), "growth": program.get("bls_occupational_growth"),
            "earnings": found["median_earnings_1yr"], "debt": found["median_debt"],
        })
    table = pd.DataFrame(rows)
    lines = [
        "# Do ViaScope's signals match real graduate outcomes?",
        "",
        f"Built {outcomes['built_at']} from {outcomes['file']}.",
        "",
        f"Field and credential pairs with both a ViaScope signal and real outcomes: **{len(table)}**.",
        "",
    ]
    if len(table) >= 10:
        rho_score = table["score"].corr(table["earnings"], method="spearman")
        rho_growth = table["growth"].corr(table["earnings"], method="spearman")
        lines += [
            "| Comparison | Spearman rank correlation |",
            "|---|---|",
            f"| ViaScope score vs. median earnings one year out | {rho_score:.2f} |",
            f"| Projected job growth vs. median earnings one year out | {rho_growth:.2f} |",
            "",
            "Read these as descriptive checks across fields, not causal effects. One-year earnings favor fields with",
            "fast entry into work and say little about long-run outcomes.",
            "",
            "## Highest and lowest earnings among matched fields",
            "",
        ]
        shown = pd.concat([table.nlargest(5, "earnings"), table.nsmallest(5, "earnings")])
        lines.append("| Field | Credential | ViaScope score | Median earnings, 1 year | Median debt |")
        lines.append("|---|---|---|---|---|")
        for r in shown.itertuples():
            debt = "n/a" if r.debt is None or (isinstance(r.debt, float) and math.isnan(r.debt)) else f"${int(r.debt):,}"
            lines.append(f"| {r.field} | {r.credential} | {int(r.score)} | ${int(r.earnings):,} | {debt} |")
    else:
        lines.append("Too few matched pairs to compute a correlation.")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--url")
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    if not (args.csv or args.url or args.download):
        parser.error("pass --csv, --url or --download")
    fos, source = read_field_of_study(args.csv, args.url)
    outcomes = build(fos, source)
    OUTCOMES.write_text(json.dumps(outcomes, indent=1) + "\n", encoding="utf-8")
    (ROOT / "web" / "data" / "outcomes.json").write_text(json.dumps(outcomes, indent=1) + "\n", encoding="utf-8")
    REPORT.write_text(check(outcomes), encoding="utf-8")
    print(f"Wrote {OUTCOMES.relative_to(ROOT)}: {len(outcomes['by_field'])} field rows, {len(outcomes['by_school'])} school rows")
    print(REPORT.read_text(encoding="utf-8"))
    sys.stdout.flush()


if __name__ == "__main__":
    main()
