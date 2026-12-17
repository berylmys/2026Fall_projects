"""Load and clean NYC 311 rat sightings, rodent inspections and borough census data.

Read only the columns we use from NYC Open Data (311 dataset 3q43-55fe and the
DOHMH Rodent Inspection summary made by scripts/download_inspections.py).
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

# Columns we need from the 311 CSV.
USECOLS: list[str] = [
    "Unique Key",
    "Created Date",
    "Closed Date",
    "Status",
    "Location Type",
    "Incident Zip",
    "Incident Address",
    "Borough",
    "Community Board",
    "Latitude",
    "Longitude",
]

# Date format in the NYC export.
DATE_FORMAT: str = "%m/%d/%Y %I:%M:%S %p"

# Borough names we use in the analysis.
BOROUGHS: list[str] = ["Bronx", "Brooklyn", "Manhattan", "Queens", "Staten Island"]


def normalize_borough(value: object) -> str | None:
    """Clean up a borough name. Return None for unknown names.

    >>> normalize_borough("STATEN ISLAND")
    'Staten Island'
    >>> normalize_borough(" brooklyn ")
    'Brooklyn'
    >>> normalize_borough("Unspecified") is None
    True
    >>> normalize_borough(float("nan")) is None
    True
    """
    if not isinstance(value, str):
        return None
    name = value.strip().title()
    return name if name in BOROUGHS else None


def normalize_zip(value: object) -> str | None:
    """Keep five-digit NYC ZIP codes (prefixes 100–104 or 110–116).

    Handle values like 10472.0 and ZIP+4 too.

    >>> normalize_zip(10472.0)
    '10472'
    >>> normalize_zip("11204-1234")
    '11204'
    >>> normalize_zip("83") is None
    True
    >>> normalize_zip("90210") is None
    True
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    text = str(value).strip()
    if text.endswith(".0"):
        text = text[:-2]
    text = text.split("-")[0]
    if len(text) != 5 or not text.isdigit():
        return None
    if text[:3] in {"100", "101", "102", "103", "104"} or text[:3] in {
        "110", "111", "112", "113", "114", "115", "116"
    }:
        return text
    return None


def clean_sightings(raw: pd.DataFrame) -> pd.DataFrame:
    """Clean dates, boroughs, ZIP codes, and addresses.

    Drop duplicate Unique Keys, add year and month, and sort by date.

    >>> raw = pd.DataFrame({
    ...     "Unique Key": [1, 1, 2],
    ...     "Created Date": ["01/02/2010 09:38:29 AM"] * 2 + ["12/13/2022 06:52:10 PM"],
    ...     "Closed Date": [None, None, "12/13/2022 06:52:10 PM"],
    ...     "Status": ["Pending", "Pending", "Closed"],
    ...     "Location Type": ["Other", "Other", "Vacant Lot"],
    ...     "Incident Zip": [11432.0, 11432.0, 10472.0],
    ...     "Incident Address": ["1  MAIN ST", "1  MAIN ST", None],
    ...     "Borough": ["QUEENS", "QUEENS", "Unspecified"],
    ...     "Community Board": ["12 QUEENS"] * 2 + ["Unspecified BRONX"],
    ...     "Latitude": [40.7, 40.7, None], "Longitude": [-73.8, -73.8, None]})
    >>> out = clean_sightings(raw)
    >>> len(out), list(out["year"]), out["Incident Address"].iloc[0]
    (2, [2010, 2022], '1 MAIN ST')
    >>> out["Borough"].isna().tolist()
    [False, True]
    """
    df = raw.copy()
    df = df.drop_duplicates(subset="Unique Key")
    df["Created Date"] = pd.to_datetime(df["Created Date"], format=DATE_FORMAT)
    df["Closed Date"] = pd.to_datetime(
        df["Closed Date"], format=DATE_FORMAT, errors="coerce"
    )
    df["Borough"] = df["Borough"].map(normalize_borough)
    df["Incident Zip"] = df["Incident Zip"].map(normalize_zip)
    df["Incident Address"] = (
        df["Incident Address"].astype("string").str.split().str.join(" ").str.upper()
    )
    df["year"] = df["Created Date"].dt.year
    df["month"] = df["Created Date"].dt.month
    return df.sort_values("Created Date").reset_index(drop=True)


def load_sightings(path: str | Path) -> pd.DataFrame:
    """Read the columns we need from the 311 CSV and clean them."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. See data/README.md for how to obtain the raw data."
        )
    raw = pd.read_csv(
        path,
        usecols=USECOLS,
        dtype={"Incident Zip": "string", "Incident Address": "string"},
    )
    return clean_sightings(raw)


def load_population(path: str | Path) -> pd.DataFrame:
    """Read borough census counts and check the borough names."""
    pop = pd.read_csv(path)
    bad = set(pop["borough"]) - set(BOROUGHS)
    if bad:
        raise ValueError(f"Unknown borough names in population file: {sorted(bad)}")
    return pop[["borough", "year", "population"]].astype(
        {"year": int, "population": int}
    )


def population_by_year(anchors: pd.DataFrame, years: list[int]) -> pd.DataFrame:
    """Estimate populations between census years using a straight line.

    Between the 2010 and 2020 censuses, each borough's population is linearly
    interpolated (``np.interp``). Outside those years the closest census count is
    carried forward or back, so 2021-2023 use the 2020 census. This is an
    assumption: the Census Bureau's post-2020 estimates show NYC losing residents
    in 2021, so rates for 2021-22 may be slightly understated. H1 reports the
    borough ranking under the 2010 count, the 2020 count and this interpolation
    (table ``h1_population_sensitivity``).

    >>> anchors = pd.DataFrame({"borough": ["Bronx", "Bronx"],
    ...                         "year": [2010, 2020], "population": [100, 200]})
    >>> population_by_year(anchors, [2010, 2015, 2023])["population"].tolist()
    [100.0, 150.0, 200.0]
    """
    rows = []
    for borough, grp in anchors.groupby("borough"):
        grp = grp.sort_values("year")
        values = np.interp(years, grp["year"], grp["population"])
        rows.extend(
            {"borough": borough, "year": y, "population": float(v)}
            for y, v in zip(years, values)
        )
    return pd.DataFrame(rows)


# ZIP codes created after the 2010 ZCTAs that MODZCTA areas are built on.
# 11249 (Williamsburg waterfront) was split from 11211 in 2011.
ZIP_ALIASES: dict[str, str] = {"11249": "11211"}


def load_zip_population(path: str | Path) -> pd.DataFrame:
    r"""Read the MODZCTA population file and return one row per ZIP code.

    NYC DOHMH's Modified ZIP Code Tabulation Areas (MODZCTA) join small
    business or single-building ZIP codes to the residential area around them,
    so every area has residents. The file lists, for each area, the ZCTAs it
    contains and its population estimate (``pop_est``, 2014-2018 ACS 5-year).

    Returns columns ``zip``, ``area`` (the MODZCTA) and ``population`` (the
    area's population, repeated for every ZIP in it).

    >>> import io
    >>> csv = io.StringIO("modzcta,zcta,pop_est\n10001,\"10001, 10119\",23072\n"
    ...                   "11211,11211,102624\n99999,99999,0\n")
    >>> out = load_zip_population(csv)
    >>> out["zip"].tolist(), out["area"].tolist()
    (['10001', '10119', '11211', '11249'], ['10001', '10001', '11211', '11211'])
    """
    raw = pd.read_csv(path, dtype={"modzcta": "string", "zcta": "string"})
    raw = raw[raw["pop_est"] > 0]
    rows = [
        {"zip": z.strip(), "area": str(r.modzcta), "population": int(r.pop_est)}
        for r in raw.itertuples() for z in str(r.zcta).split(",")
    ]
    out = pd.DataFrame(rows)
    area_of = dict(zip(out["zip"], out["area"]))
    extra = [{"zip": z, "area": area_of[target],
              "population": int(out.loc[out["zip"] == target, "population"].iloc[0])}
             for z, target in ZIP_ALIASES.items() if target in area_of and z not in area_of]
    return pd.concat([out, pd.DataFrame(extra)], ignore_index=True)


def file_sha256(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """Read the file in chunks to get its SHA-256 hash."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def same_records(path_a: str | Path, path_b: str | Path, key: str = "Unique Key") -> bool:
    """Check whether both CSVs have the same set of keys and row count."""
    keys_a = pd.read_csv(path_a, usecols=[key])[key]
    keys_b = pd.read_csv(path_b, usecols=[key])[key]
    return set(keys_a) == set(keys_b) and len(keys_a) == len(keys_b)


# Inspection types whose result says what the inspector found at the property.
# "Treatments" (baiting, monitoring), "Clean Ups" and "Stoppage" rows record
# treatment work, not an inspection outcome.
OUTCOME_TYPES: tuple[str, ...] = ("initial", "compliance")

# Columns in the summary CSV written by scripts/download_inspections.py.
INSPECTION_COLUMNS: list[str] = ["year", "borough", "zip_code", "inspection_type",
                                 "result", "n"]


def classify_inspection(inspection_type: object, result: object) -> str:
    """Put one inspection row into an outcome group.

    Returns ``"rat_activity"``, ``"passed"`` or ``"other_problem"`` for initial and
    compliance inspections, and ``"treatment"`` for baiting, monitoring, clean-ups
    and stoppages. The original analysis counted every non-"Passed" row as
    "Failed", including treatment visits (critique B7).

    Any result that mentions rat activity counts as rat activity, including
    "Failed for Rat Activity and Other Reason".

    >>> classify_inspection("Initial", "Failed for Rat Activity")
    'rat_activity'
    >>> classify_inspection("Compliance", "Failed for Rat Activity and Other Reason")
    'rat_activity'
    >>> classify_inspection("COMPLIANCE", "Passed")
    'passed'
    >>> classify_inspection("Initial", "Failed for Other Reason")
    'other_problem'
    >>> classify_inspection("Treatments", "Bait applied")
    'treatment'
    >>> classify_inspection("Treatments", "Monitoring visit")
    'treatment'
    >>> classify_inspection("Clean Ups", "Cleanup done")
    'treatment'
    """
    kind = str(inspection_type).strip().lower()
    if kind not in OUTCOME_TYPES:
        return "treatment"
    outcome = str(result).strip().lower()
    if "rat activity" in outcome:
        return "rat_activity"
    if outcome == "passed":
        return "passed"
    return "other_problem"


def clean_inspections(raw: pd.DataFrame) -> pd.DataFrame:
    """Clean the inspection summary and add ``kind`` and ``outcome`` columns.

    >>> raw = pd.DataFrame({
    ...     "year": [2015, 2015, 2015, None],
    ...     "borough": ["Manhattan", "STATEN ISLAND", "Bronx", "Bronx"],
    ...     "zip_code": ["10001", "10301.0", None, "10451"],
    ...     "inspection_type": ["Initial", "Treatments", "Compliance", "Initial"],
    ...     "result": ["Failed for Rat Activity", "Bait applied", "Passed", "Passed"],
    ...     "n": [5, 7, 2, 1]})
    >>> out = clean_inspections(raw)
    >>> out["borough"].tolist(), out["zip_code"].isna().tolist()
    (['Manhattan', 'Staten Island', 'Bronx'], [False, False, True])
    >>> out["zip_code"].tolist()[:2], out["outcome"].tolist()
    (['10001', '10301'], ['rat_activity', 'treatment', 'passed'])
    """
    df = raw[INSPECTION_COLUMNS].copy()
    df = df.dropna(subset=["year"])
    df["year"] = df["year"].astype(int)
    df["n"] = df["n"].astype(int)
    df["borough"] = df["borough"].map(normalize_borough)
    df["zip_code"] = df["zip_code"].map(normalize_zip)
    df["kind"] = df["inspection_type"].astype(str).str.strip().str.lower()
    df["outcome"] = [classify_inspection(t, r)
                     for t, r in zip(df["inspection_type"], df["result"])]
    return df.reset_index(drop=True)


def load_inspections(path: str | Path) -> pd.DataFrame:
    """Read the inspection summary CSV and clean it."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python scripts/download_inspections.py` first."
        )
    raw = pd.read_csv(path, dtype={"zip_code": "string"})
    return clean_inspections(raw)
