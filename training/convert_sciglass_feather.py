"""Convert the full SciGlass feather (283k rows x 794 cols) to parquet, values untouched.

Why: the app's DuckDB build can read parquet but not Arrow/feather. This is a pure format
conversion: no row is dropped, no value is changed, no unit is converted.

Input : --feather <sciglass.feather>        (read only)
Output: data/supplement/sciglass_full/sciglass_full.parquet   raw wide table (zstd)
        data/supplement/sciglass_full/SCIGLASS_FULL_REPORT.md counts per column group / property

Column names are flattened from the source MultiIndex strings, e.g. "('property', 'Tg')" ->
"property.Tg", "('compounds', 'SiO2')" -> "compounds.SiO2", "('elements', 'Si')" -> "elements.Si".

Run: uv run --no-project --with pyarrow --with pandas python training/convert_sciglass_feather.py --feather <path>
"""
import argparse
import re
from pathlib import Path

import pyarrow as pa
import pyarrow.feather as pf
import pyarrow.parquet as pq

OUT = Path(__file__).resolve().parent.parent / "data" / "supplement" / "sciglass_full"


def flat(name: str) -> str:
    m = re.fullmatch(r"\(\s*'([^']*)'\s*,\s*'([^']*)'\s*\)", name)
    return f"{m.group(1)}.{m.group(2)}" if m else name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feather", required=True)
    a = ap.parse_args()
    t = pf.read_table(a.feather)
    names = [flat(n) for n in t.schema.names]
    if len(set(names)) != len(names):
        raise SystemExit("flattened column names are not unique; refusing to continue")
    t = t.rename_columns(names)
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / "sciglass_full.parquet"
    pq.write_table(t, out, compression="zstd")
    back = pq.read_table(out)
    assert back.num_rows == t.num_rows and back.num_columns == t.num_columns

    groups = {}
    for n in names:
        groups.setdefault(n.split(".")[0] if "." in n else "other", []).append(n)
    lines = [
        "# SciGlass full (feather -> parquet) report",
        "",
        f"- rows: {t.num_rows}",
        f"- columns: {t.num_columns}",
        f"- parquet size: {out.stat().st_size / 1e6:.1f} MB",
        "- values untouched; units as in the source (basis mol%/wt% NOT stated; see AGENTS.md caveats on Tg/strain point)",
        "",
        "## Column groups",
    ]
    lines += [f"- {g}: {len(c)} columns" for g, c in groups.items()]
    lines += ["", "## Non-null counts of the properties"]
    cnt = []
    for n in groups.get("property", []):
        col = t.column(n)
        cnt.append((n, t.num_rows - col.null_count))
    cnt.sort(key=lambda x: -x[1])
    lines += [f"- {n}: {c}" for n, c in cnt[:40]]
    (OUT / "SCIGLASS_FULL_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    import sys

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
