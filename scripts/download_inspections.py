"""Download a summary of DOHMH rodent inspections from NYC Open Data.

    python scripts/download_inspections.py [--end 2023-06-25] [--out data/Rodent_Inspection_summary.csv]

The full Rodent Inspection dataset (p937-wjvj) has millions of rows, which is too big
for GitHub. The analysis only needs counts, so this script asks the Open Data API
(SoQL) to count inspections by borough, ZIP code, inspection type and result, one
year at a time. The result is a small CSV (about 1.2 MB) that is committed with the
code as data/Rodent_Inspection_summary.csv, so H4 runs without this script.

The API is sometimes slow or busy (HTTP 503 / timeouts). The script retries, splits a
slow year into months, and caches each finished year in data/raw/_inspection_parts/,
so running it again only fetches what is still missing. The cache is git-ignored.
Setting the environment variable SODA_APP_TOKEN (a free NYC Open Data app token)
reduces throttling but is not required.

The default end date matches the 311 snapshot used in this project (25 June 2023).

If the API keeps failing, download the full CSV yourself (dataset page -> Export -> CSV),
save it as data/raw/Rodent_Inspection.csv (git-ignored, too big for GitHub), and run

    python scripts/download_inspections.py --from-file data/raw/Rodent_Inspection.csv

That builds the same small summary locally, without the API.
"""

from __future__ import annotations

import argparse
import io
import os
import time
from pathlib import Path

import pandas as pd
import requests

ENDPOINT = "https://data.cityofnewyork.us/resource/p937-wjvj.csv"
GROUP_COLUMNS = ["borough", "zip_code", "inspection_type", "result"]
PAGE_SIZE = 50_000
TIMEOUT = 300
RETRIES = 4


def build_query(start: pd.Timestamp, end_exclusive: pd.Timestamp, offset: int = 0,
                limit: int = PAGE_SIZE) -> dict[str, str]:
    """SoQL parameters for grouped counts with start <= inspection_date < end_exclusive.

    >>> q = build_query(pd.Timestamp("2015-01-01"), pd.Timestamp("2016-01-01"))
    >>> q["$where"]
    "inspection_date >= '2015-01-01T00:00:00' AND inspection_date < '2016-01-01T00:00:00'"
    >>> q["$group"]
    'borough, zip_code, inspection_type, result'
    """
    cols = ", ".join(GROUP_COLUMNS)
    return {
        "$select": f"{cols}, count(*) AS n",
        "$where": f"inspection_date >= '{start:%Y-%m-%dT%H:%M:%S}' "
                  f"AND inspection_date < '{end_exclusive:%Y-%m-%dT%H:%M:%S}'",
        "$group": cols,
        "$limit": str(limit),
        "$offset": str(offset),
    }


def periods(start: str, end: str) -> list[tuple[int, pd.Timestamp, pd.Timestamp]]:
    """Split [start, end] (inclusive) into calendar years.

    >>> [(y, str(a.date()), str(b.date())) for y, a, b in periods("2022-03-01", "2023-06-25")]
    [(2022, '2022-03-01', '2023-01-01'), (2023, '2023-01-01', '2023-06-26')]
    """
    first, last = pd.Timestamp(start), pd.Timestamp(end) + pd.Timedelta(days=1)
    out = []
    for year in range(first.year, last.year + 1):
        a = max(first, pd.Timestamp(year, 1, 1))
        b = min(last, pd.Timestamp(year + 1, 1, 1))
        if a < b:
            out.append((year, a, b))
    return out


def request_csv(params: dict[str, str], endpoint: str = ENDPOINT,
                dtype: object = None) -> pd.DataFrame:
    """Get one page of CSV from the Open Data API, retrying when it is busy."""
    headers = {}
    if os.environ.get("SODA_APP_TOKEN"):
        headers["X-App-Token"] = os.environ["SODA_APP_TOKEN"]
    for attempt in range(1, RETRIES + 1):
        try:
            resp = requests.get(endpoint, params=params, headers=headers, timeout=TIMEOUT)
            if resp.status_code == 200:
                return pd.read_csv(io.StringIO(resp.text), dtype=dtype)
            problem = f"HTTP {resp.status_code}: {resp.text[:300]}"
            if resp.status_code not in (429, 500, 502, 503, 504):
                raise RuntimeError(f"Open Data API refused the query. {problem}")
        except requests.exceptions.RequestException as err:
            problem = f"{type(err).__name__}"
        if attempt == RETRIES:
            raise TimeoutError(f"Gave up after {RETRIES} tries ({problem})")
        wait = 15 * attempt
        print(f"    busy ({problem.splitlines()[0][:80]}); retrying in {wait}s")
        time.sleep(wait)
    raise AssertionError("unreachable")


def fetch(start: pd.Timestamp, end_exclusive: pd.Timestamp) -> pd.DataFrame:
    """Fetch grouped counts for one date range."""
    pages, offset = [], 0
    while True:
        page = request_csv(build_query(start, end_exclusive, offset),
                           dtype={"zip_code": "string"})
        pages.append(page)
        if len(page) < PAGE_SIZE:
            return pd.concat(pages, ignore_index=True)
        offset += PAGE_SIZE


def fetch_year(year: int, start: pd.Timestamp, end_exclusive: pd.Timestamp) -> pd.DataFrame:
    """Fetch one year in a single query, or month by month if that is too slow."""
    try:
        table = fetch(start, end_exclusive)
    except TimeoutError:
        print(f"    {year} is too slow as one query; fetching month by month")
        months = pd.date_range(start, end_exclusive, freq="MS").union([start, end_exclusive])
        parts = [fetch(a, b) for a, b in zip(months[:-1], months[1:])]
        # Months were counted separately, so add their counts together.
        table = (pd.concat(parts, ignore_index=True)
                 .groupby(GROUP_COLUMNS, dropna=False, as_index=False)["n"].sum())
    table.insert(0, "year", year)
    return table


def summarize_file(path: Path, start: str, end: str, chunksize: int = 500_000) -> pd.DataFrame:
    """Build the summary from a full CSV export instead of the API.

    Column names are matched without regard to case, so both the export's
    ``INSPECTION_DATE`` and the API's ``inspection_date`` work.
    """
    wanted = ["inspection_date"] + GROUP_COLUMNS
    header = pd.read_csv(path, nrows=0).columns
    lookup = {c.strip().lower(): c for c in header}
    missing = [w for w in wanted if w not in lookup]
    if missing:
        raise ValueError(f"{path} has no column(s) {missing}. Columns found: {list(header)}")
    first = pd.Timestamp(start)
    last = pd.Timestamp(end) + pd.Timedelta(days=1)
    parts = []
    for chunk in pd.read_csv(path, usecols=[lookup[w] for w in wanted], dtype=str,
                             chunksize=chunksize):
        chunk.columns = [c.strip().lower() for c in chunk.columns]
        dates = pd.to_datetime(chunk["inspection_date"], errors="coerce", format="mixed")
        chunk = chunk[(dates >= first) & (dates < last)].assign(year=dates.dt.year, n=1)
        parts.append(chunk.groupby(["year"] + GROUP_COLUMNS, dropna=False, as_index=False)["n"]
                     .sum())
        print(f"  read {sum(len(p) for p in parts):,} grouped rows so far")
    table = pd.concat(parts, ignore_index=True)
    return (table.groupby(["year"] + GROUP_COLUMNS, dropna=False, as_index=False)["n"].sum()
            .astype({"year": int}))


def main() -> None:
    """Download every year (using the cache), combine, save and print a quick check."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--start", default="2010-01-01")
    parser.add_argument("--end", default="2023-06-25")
    parser.add_argument("--out", default="data/Rodent_Inspection_summary.csv")
    parser.add_argument("--from-file", help="build the summary from a downloaded full CSV")
    args = parser.parse_args()

    out = Path(args.out)
    if args.from_file:
        print(f"Summarizing {args.from_file} from {args.start} to {args.end} ...")
        summary = summarize_file(Path(args.from_file), args.start, args.end)
        summary.to_csv(out, index=False)
        report(summary, out)
        return

    cache = Path("data/raw/_inspection_parts")
    cache.mkdir(parents=True, exist_ok=True)
    print(f"Counting rodent inspections from {args.start} to {args.end} ...")
    tables = []
    for year, a, b in periods(args.start, args.end):
        part = cache / f"{year}_{a:%m%d}_{b:%Y%m%d}.csv"
        if part.exists():
            print(f"  {year}: cached")
            tables.append(pd.read_csv(part, dtype={"zip_code": "string"}))
            continue
        print(f"  {year}: fetching ...")
        table = fetch_year(year, a, b)
        table.to_csv(part, index=False)
        print(f"  {year}: {table['n'].sum():,} inspections")
        tables.append(table)

    summary = pd.concat(tables, ignore_index=True)
    summary.to_csv(out, index=False)
    report(summary, out)


def report(summary: pd.DataFrame, out: Path) -> None:
    """Print where the summary was saved and the counts by type and result."""
    print(f"\nSaved {out} ({len(summary):,} rows, {summary['n'].sum():,} inspections)")
    print("\nRows by inspection type and result (check these labels):")
    print(summary.groupby(["inspection_type", "result"], dropna=False)["n"].sum().to_string())


if __name__ == "__main__":
    main()
