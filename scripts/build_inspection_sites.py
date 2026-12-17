"""Build the small table of inspected sites used by experiment S3.

    python scripts/download_inspection_lots.py     # first: about 2 million rows
    python scripts/build_inspection_sites.py

Reads data/raw/Rodent_Inspection_lots.csv and counts initial inspections by year, whether
rats were found at the same lot in the two years before, and outcome. The output is a very
small CSV that is committed with the code.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from ratsight.sites import summarize_sites


def main() -> None:
    """Read the raw file, save the table and print a check."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--window-days", type=int, default=730,
                        help="how far back to look for rats at the same lot")
    parser.add_argument("--out", default="data/inspection_sites.csv")
    args = parser.parse_args()

    inspections = pd.read_csv(Path(args.raw_dir) / "Rodent_Inspection_lots.csv", dtype=str)
    print(f"{len(inspections):,} inspections")
    table = summarize_sites(inspections, args.window_days)
    table.to_csv(args.out, index=False)
    print(f"Saved {args.out} ({len(table):,} rows, {table['n'].sum():,} initial inspections)")


if __name__ == "__main__":
    main()
