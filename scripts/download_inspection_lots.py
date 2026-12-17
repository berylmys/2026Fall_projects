"""Download row-level rodent inspections (with tax lot) and PLUTO land use.

    python scripts/download_inspection_lots.py [--end 2023-06-25]

The committed inspection summary has no tax lot, so it cannot say which kind of site
was inspected or whether the same site was inspected before. This script gets

- every initial and compliance inspection from NYC Open Data's Rodent Inspection data
  (p937-wjvj) with its date, result and tax lot (borough, block, lot), and
- the land use of every tax lot from PLUTO (64uk-42ks, NYC Department of City Planning).

Both files are large, so they are saved in data/raw/ (git-ignored). Next, run
scripts/build_inspection_sites.py to make the small table the analysis uses.
Each finished year is cached, so running this again only fetches what is missing.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from download_inspections import periods, request_csv

PLUTO_ENDPOINT = "https://data.cityofnewyork.us/resource/64uk-42ks.csv"
PAGE = 100_000
INSPECTION_FIELDS = ["job_id", "inspection_date", "inspection_type", "result",
                     "boro_code", "block", "lot"]
PLUTO_FIELDS = ["bbl", "landuse", "appbbl", "version"]


def lots_query(start: pd.Timestamp, end_exclusive: pd.Timestamp, offset: int = 0,
               limit: int = PAGE) -> dict[str, str]:
    """SoQL parameters for single inspections with start <= inspection_date < end_exclusive.

    >>> q = lots_query(pd.Timestamp("2020-01-01"), pd.Timestamp("2021-01-01"))
    >>> "inspection_type in ('Initial', 'Compliance')" in q["$where"], q["$order"]
    (True, ':id')
    """
    return {
        "$select": ", ".join(INSPECTION_FIELDS),
        "$where": f"inspection_date >= '{start:%Y-%m-%dT%H:%M:%S}' "
                  f"AND inspection_date < '{end_exclusive:%Y-%m-%dT%H:%M:%S}' "
                  f"AND inspection_type in ('Initial', 'Compliance')",
        "$order": ":id",   # a fixed order, so pages do not overlap
        "$limit": str(limit),
        "$offset": str(offset),
    }


def fetch_pages(make_params, endpoint: str | None = None) -> pd.DataFrame:
    """Fetch pages until one is not full. ``make_params`` maps an offset to query parameters."""
    pages, offset = [], 0
    while True:
        kwargs = {"endpoint": endpoint} if endpoint else {}
        page = request_csv(make_params(offset), dtype=str, **kwargs)
        pages.append(page)
        if len(page) < PAGE:
            return pd.concat(pages, ignore_index=True)
        offset += PAGE


def main() -> None:
    """Download both files into data/raw/."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--start", default="2010-01-01")
    parser.add_argument("--end", default="2023-06-25")
    parser.add_argument("--raw-dir", default="data/raw")
    args = parser.parse_args()

    raw = Path(args.raw_dir)
    cache = raw / "_inspection_lot_parts"
    cache.mkdir(parents=True, exist_ok=True)

    pluto_path = raw / "pluto_landuse.csv"
    if not pluto_path.exists():
        print("PLUTO: fetching ...")
        pluto = fetch_pages(lambda offset: {
            "$select": ", ".join(PLUTO_FIELDS), "$order": ":id",
            "$limit": str(PAGE), "$offset": str(offset)}, PLUTO_ENDPOINT)
        pluto.to_csv(pluto_path, index=False)
        print(f"PLUTO: {len(pluto):,} lots, version {pluto['version'].iloc[0]}")

    tables = []
    for year, a, b in periods(args.start, args.end):
        part = cache / f"{year}_{a:%m%d}_{b:%Y%m%d}.csv"
        if not part.exists():
            print(f"  {year}: fetching ...")
            fetch_pages(lambda offset: lots_query(a, b, offset)).to_csv(part, index=False)
        table = pd.read_csv(part, dtype=str)
        print(f"  {year}: {len(table):,} inspections")
        tables.append(table)
    out = raw / "Rodent_Inspection_lots.csv"
    pd.concat(tables, ignore_index=True).to_csv(out, index=False)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
