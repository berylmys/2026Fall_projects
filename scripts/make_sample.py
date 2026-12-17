"""Make the small 311 sample committed in data/sample/.

    python scripts/make_sample.py [--frac 0.05] [--seed 597]

Takes a random share of the rows of data/raw/Rat_Sightings.csv (only the 11
columns the analysis reads) and keeps the first and last complaint, so the
sample covers the same dates as the full file. Use it with config_sample.yaml
to run every experiment without downloading the 95 MB file. Counts and rates
are about 1/20 of the real ones, so use the sample to check the code runs, not
to quote results.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from ratsight.load import DATE_FORMAT, USECOLS

ROOT = Path(__file__).resolve().parents[1]


def make_sample(src: Path, out: Path, frac: float = 0.05, seed: int = 597) -> pd.DataFrame:
    """Write a random sample of the 311 file that keeps its first and last dates."""
    raw = pd.read_csv(src, usecols=USECOLS, dtype=str)
    dates = pd.to_datetime(raw["Created Date"], format=DATE_FORMAT)
    ends = raw.loc[[dates.idxmin(), dates.idxmax()]]
    sample = pd.concat([ends, raw.drop(ends.index).sample(frac=frac, random_state=seed)])
    sample = sample.loc[dates.loc[sample.index].sort_values().index, USECOLS]
    out.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(out, index=False)
    return sample


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", default=ROOT / "data" / "raw" / "Rat_Sightings.csv", type=Path)
    parser.add_argument("--out", default=ROOT / "data" / "sample" / "Rat_Sightings_sample.csv",
                        type=Path)
    parser.add_argument("--frac", default=0.05, type=float)
    parser.add_argument("--seed", default=597, type=int)
    args = parser.parse_args()
    s = make_sample(args.src, args.out, args.frac, args.seed)
    print(f"Wrote {len(s):,} rows to {args.out}")
