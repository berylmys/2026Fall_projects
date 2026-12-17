"""Make a small set of fake 311 records for the tests."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ratsight.load import BOROUGHS, USECOLS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def make_raw(n_per_year: dict[int, int], seed: int = 0, end_month: int = 12) -> pd.DataFrame:
    """Make test data in the same format as the NYC export."""
    rng = np.random.default_rng(seed)
    rows = []
    key = 1
    last_year = max(n_per_year)
    for year, n in n_per_year.items():
        months = end_month if year == last_year else 12
        for i in range(n):
            if i == 0:
                ts = pd.Timestamp(year, 1, 1, 9)
            elif i == 1:
                ts = pd.Timestamp(year, months, 28 if months < 12 else 31, 9)
            else:
                ts = pd.Timestamp(year, int(rng.integers(1, months + 1)),
                                  int(rng.integers(1, 29)), int(rng.integers(0, 24)))
            borough = BOROUGHS[i % 5]
            rows.append({
                "Unique Key": key,
                "Created Date": ts.strftime("%m/%d/%Y %I:%M:%S %p"),
                "Closed Date": None,
                "Status": "Closed",
                "Location Type": "3+ Family Apt. Building",
                "Incident Zip": f"{10001 + (i % 7)}",
                "Incident Address": f"{i % 40} TEST STREET",
                "Borough": borough.upper(),
                "Community Board": f"01 {borough.upper()}",
                "Latitude": 40.7,
                "Longitude": -73.9,
            })
            key += 1
    return pd.DataFrame(rows, columns=USECOLS)


@pytest.fixture
def raw_df() -> pd.DataFrame:
    """Five complete years (2015-2019) plus a partial 2020 ending in June."""
    return make_raw({2015: 100, 2016: 120, 2017: 140, 2018: 160, 2019: 180, 2020: 90},
                    end_month=6)


@pytest.fixture
def csv_path(tmp_path: Path, raw_df: pd.DataFrame) -> Path:
    """Save the fake records as a CSV."""
    path = tmp_path / "sightings.csv"
    raw_df.to_csv(path, index=False)
    return path


@pytest.fixture
def population_path() -> Path:
    """Load the census counts included with the project."""
    return ROOT / "data" / "population_boroughs.csv"


def make_inspection_summary(years: list[int], start_rate: float = 0.10,
                            step: float = 0.02) -> pd.DataFrame:
    """Make an inspection summary in the format of scripts/download_inspections.py.

    The share of initial inspections finding rat activity rises by ``step`` each
    year, so the expected trend is known. Every year also has baiting and
    monitoring rows, which must not count as inspection outcomes.
    """
    rows = []
    for i, year in enumerate(years):
        for b_idx, borough in enumerate(BOROUGHS):
            total = 100
            # Manhattan gets the highest activity share, Queens the lowest.
            bonus = {"Manhattan": 0.10, "Queens": -0.05}.get(borough, 0.0)
            active = round(total * (start_rate + step * i + bonus))
            rows += [
                {"year": year, "borough": borough.upper(), "zip_code": f"{10001 + b_idx}",
                 "inspection_type": "Initial", "result": "Failed for Rat Activity", "n": active},
                {"year": year, "borough": borough.upper(), "zip_code": f"{10001 + b_idx}",
                 "inspection_type": "Initial", "result": "Passed", "n": total - active - 5},
                {"year": year, "borough": borough.upper(), "zip_code": f"{10001 + b_idx}",
                 "inspection_type": "Initial", "result": "Failed for Other Reason", "n": 5},
                {"year": year, "borough": borough.upper(), "zip_code": f"{10001 + b_idx}",
                 "inspection_type": "Compliance", "result": "Passed", "n": 20},
                {"year": year, "borough": borough.upper(), "zip_code": f"{10001 + b_idx}",
                 "inspection_type": "Treatments", "result": "Bait applied", "n": 40},
                {"year": year, "borough": borough.upper(), "zip_code": f"{10001 + b_idx}",
                 "inspection_type": "Treatments", "result": "Monitoring visit", "n": 10},
            ]
    return pd.DataFrame(rows)


@pytest.fixture
def inspections_path(tmp_path: Path) -> Path:
    """Save a fake inspection summary covering the same years as raw_df."""
    path = tmp_path / "inspections.csv"
    make_inspection_summary([2015, 2016, 2017, 2018, 2019, 2020]).to_csv(path, index=False)
    return path


def make_inspection_sites(years: list[int]) -> pd.DataFrame:
    """Make a site table in the format of scripts/build_inspection_sites.py.

    Rats are found at 10% of apartment buildings with no history and 40% of those with
    rats found before, every year. The second group grows, so only the mix changes.
    """
    rows = []
    for i, year in enumerate(years):
        for history, n, rate in (("not inspected", 1000 - 100 * i, 0.1),
                                 ("rats found before", 100 + 100 * i, 0.4)):
            active = round(n * rate)
            for outcome, count in (("rat_activity", active), ("passed", n - active)):
                rows.append({"year": year, "borough": "Bronx", "land_use": "Apartment buildings",
                             "history": history, "block_lots": "1", "outcome": outcome,
                             "n": count})
    return pd.DataFrame(rows)


@pytest.fixture
def sites_path(tmp_path: Path) -> Path:
    """Save a fake site table covering the complete years of raw_df."""
    path = tmp_path / "inspection_sites.csv"
    make_inspection_sites([2015, 2016, 2017, 2018, 2019]).to_csv(path, index=False)
    return path
