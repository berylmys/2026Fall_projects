"""Build the small table of inspected sites used by experiment S3.

    python scripts/download_inspection_lots.py     # first: about 2 million rows + PLUTO
    python scripts/build_inspection_sites.py

Reads data/raw/Rodent_Inspection_lots.csv and data/raw/pluto_landuse.csv, and counts
initial inspections by year, borough, land use, earlier visits to the lot, lots inspected
on the block that day and result. The output (about 1.2 MB) is committed with the code.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from ratsight.sites import summarize_sites


def main() -> None:
    """Read both raw files, save the table and print a check."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--window-days", type=int, default=730,
                        help="how far back to look for earlier visits to the same lot")
    parser.add_argument("--out", default="data/inspection_sites.csv")
    args = parser.parse_args()

    raw = Path(args.raw_dir)
    inspections = pd.read_csv(raw / "Rodent_Inspection_lots.csv", dtype=str)
    pluto = pd.read_csv(raw / "pluto_landuse.csv", dtype=str)
    print(f"{len(inspections):,} inspections, {len(pluto):,} PLUTO lots "
          f"(version {pluto['version'].iloc[0]})")
    table = summarize_sites(inspections, pluto, args.window_days)
    table.to_csv(args.out, index=False)
    print(f"Saved {args.out} ({len(table):,} rows, {table['n'].sum():,} initial inspections)")


if __name__ == "__main__":
    main()
