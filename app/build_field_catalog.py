"""Build the compact field catalog the AI matcher chooses from.

Each field lists its IPEDS name and the occupations BLS links to it, so the model can
match a learner's own words ("I like fixing cars") to fields by meaning. The model may
only return codes from this catalog.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "site" / "public" / "data"
OUT = ROOT / "site" / "app" / "api" / "match" / "fields.json"


def main() -> None:
    programs = json.loads((DATA / "programs.json").read_text(encoding="utf-8"))["programs"]
    occupations = json.loads((DATA / "occupations.json").read_text(encoding="utf-8"))["by_cip2"]
    names = {}
    for program in programs:
        if program["cip2"] != 99:  # IPEDS all-programs total, not a field
            names[program["cip2"]] = program["cip2_name"]
    catalog = []
    for cip2, name in sorted(names.items()):
        jobs = sorted(occupations.get(str(cip2), []), key=lambda o: -(o.get("annual_openings") or 0))
        titles = []
        for job in jobs:
            if job["title"] not in titles:
                titles.append(job["title"])
            if len(titles) == 8:
                break
        catalog.append({"cip2": cip2, "name": name, "jobs": titles})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(catalog, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {len(catalog)} fields to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
