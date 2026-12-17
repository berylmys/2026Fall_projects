"""Describe which sites were inspected: land use, earlier visits and block sweeps.

Rodent inspection records have no site type. These functions add it from the tax lot
(BBL: borough, block, lot) through PLUTO, the city's land-use file, and use the lot and
date to see whether the same site was inspected before.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ratsight.load import BOROUGHS, classify_inspection

# PLUTO LandUse codes, joined into groups that are large enough to compare.
LAND_USE: dict[str, str] = {
    "01": "1-2 family homes",
    "02": "Apartment buildings",
    "03": "Apartment buildings",
    "04": "Mixed residential and commercial",
    "05": "Commercial and office",
    "06": "Industrial, transport and utility",
    "07": "Industrial, transport and utility",
    "08": "Public facilities and institutions",
    "09": "Open space and recreation",
    "10": "Parking",
    "11": "Vacant land",
}
NOT_MATCHED = "Not in PLUTO"
NO_LAND_USE = "Land use missing"

SITE_COLUMNS: list[str] = ["year", "borough", "land_use", "history", "block_lots",
                           "outcome", "n"]

# Ways to group sites when asking how much of a change comes from the mix of sites.
SITE_FACTORS: dict[str, list[str]] = {
    "land use": ["land_use"],
    "earlier visits": ["history"],
    "lots inspected on the block": ["block_lots"],
    "all three and borough": ["land_use", "history", "block_lots", "borough"],
}

HISTORY: list[str] = ["rats found before", "inspected, no rats found", "not inspected"]


def make_bbl(boro: pd.Series, block: pd.Series, lot: pd.Series) -> pd.Series:
    """Join borough code, block and lot into the 10-digit BBL. Invalid parts give NA.

    >>> make_bbl(pd.Series(["3", "1", None, "3"]), pd.Series(["1793", "16.0", "5", "0"]),
    ...          pd.Series(["94", "7501", "1", "1"])).tolist()
    ['3017930094', '1000167501', <NA>, <NA>]
    """
    b, k, t = (pd.to_numeric(s, errors="coerce") for s in (boro, block, lot))
    ok = b.between(1, 5) & k.between(1, 99_999) & t.between(1, 9_999)
    number = (b * 1_000_000_000 + k * 10_000 + t).where(ok)
    return number.astype("Int64").astype("string")


def land_use_lookup(pluto: pd.DataFrame) -> pd.Series:
    """Map every BBL in PLUTO to a land-use group, including retired lot numbers.

    When a lot is merged, split or turned into a condominium, PLUTO lists its new
    number and keeps the earlier one in ``appbbl``. Earlier numbers are added when
    they are not in use now and all lots that came from them have the same land use.

    >>> pluto = pd.DataFrame({"bbl": ["1000010001.00000000", "1000017501", "1000010005"],
    ...                       "landuse": ["1", "03", None],
    ...                       "appbbl": [None, "1000010002.0", None]})
    >>> land_use_lookup(pluto).to_dict()  # doctest: +NORMALIZE_WHITESPACE
    {'1000010001': '1-2 family homes', '1000017501': 'Apartment buildings',
     '1000010005': 'Land use missing', '1000010002': 'Apartment buildings'}
    """
    def clean(s: pd.Series) -> pd.Series:
        return s.astype("string").str.replace(r"\.0*$", "", regex=True)

    use = (clean(pluto["landuse"]).str.zfill(2).map(LAND_USE).fillna(NO_LAND_USE).astype(str))
    current = pd.Series(use.to_numpy(), index=clean(pluto["bbl"]).to_numpy())
    current = current[~current.index.duplicated()]
    old = pd.DataFrame({"old": clean(pluto["appbbl"]), "use": use}).dropna(subset=["old"])
    old = old[~old["old"].isin(current.index) & (old["old"] != "0")]
    same = old.groupby("old")["use"].agg(["nunique", "first"])
    earlier = same.loc[same["nunique"] == 1, "first"]
    return pd.concat([current, earlier])


def prior_history(bbl: pd.Series, date: pd.Series, active: pd.Series,
                  window_days: int = 730) -> pd.DataFrame:
    """For each inspection, was the same lot inspected in the ``window_days`` before it?

    ``visited`` is true when the lot had any earlier inspection in the window, and
    ``found`` when at least one of those found rat activity. Inspections on the same
    day do not count as earlier. Rows with no BBL get NA. A fixed window keeps years
    comparable: without one, later years look like more repeat visits only because
    there are more earlier years to look back on.

    >>> d = pd.to_datetime(["2015-01-01", "2015-06-01", "2018-01-01", "2018-01-01"])
    >>> out = prior_history(pd.Series(["a", "a", "a", "b"]), pd.Series(d),
    ...                     pd.Series([True, False, False, False]))
    >>> out["visited"].tolist(), out["found"].tolist()
    ([False, True, False, False], [False, True, False, False])
    """
    day = pd.to_datetime(date).dt.normalize()
    df = pd.DataFrame({"bbl": bbl, "day": day, "active": active.astype(bool)})
    known = df[df["bbl"].notna()]
    per_day = (known.groupby(["bbl", "day"], as_index=False)["active"].max()
               .sort_values(["bbl", "day"]))
    window = pd.Timedelta(days=window_days)
    last_visit = per_day.groupby("bbl")["day"].shift()
    per_day["visited"] = (per_day["day"] - last_visit) <= window
    last_found = per_day["day"].where(per_day["active"]).groupby(per_day["bbl"]).ffill()
    last_found = last_found.groupby(per_day["bbl"]).shift()
    per_day["found"] = (per_day["day"] - last_found) <= window
    merged = known[["bbl", "day"]].merge(
        per_day[["bbl", "day", "visited", "found"]], on=["bbl", "day"], how="left")
    merged.index = known.index
    return merged[["visited", "found"]].reindex(df.index).astype("boolean")


def lots_on_block(bbl: pd.Series, date: pd.Series) -> pd.Series:
    """Count the different lots inspected on the same block on the same day.

    Area-wide inspections cover a block lot by lot, so many lots on one block on one
    day suggest a planned sweep, and a single lot suggests a visit to that address.

    >>> d = pd.Series(pd.to_datetime(["2015-01-01 09:00", "2015-01-01 10:00", "2015-01-02 09:00"]))
    >>> lots_on_block(pd.Series(["1000010001", "1000010002", "1000010003"]), d).tolist()
    [2, 2, 1]
    """
    key = [bbl.str[:6], pd.to_datetime(date).dt.normalize()]
    return bbl.groupby(key).transform("nunique").astype("Int64")


def summarize_sites(inspections: pd.DataFrame, pluto: pd.DataFrame,
                    window_days: int = 730) -> pd.DataFrame:
    """Turn row-level inspections into counts of initial inspections by kind of site.

    One row per year, borough, land-use group, earlier history, lots inspected on the
    block that day and outcome, with the number of initial inspections in ``n``.
    Compliance inspections are used for the history but not counted.
    """
    df = inspections.copy()
    df["date"] = pd.to_datetime(df["inspection_date"])
    df["bbl"] = make_bbl(df["boro_code"], df["block"], df["lot"])
    df["outcome"] = [classify_inspection(t, r)
                     for t, r in zip(df["inspection_type"], df["result"])]
    past = prior_history(df["bbl"], df["date"], df["outcome"] == "rat_activity", window_days)
    df["history"] = np.select(
        [past["found"].fillna(False).astype(bool), past["visited"].fillna(False).astype(bool)],
        HISTORY[:2], HISTORY[2])
    df.loc[df["bbl"].isna(), "history"] = "unknown lot"

    first = df[df["inspection_type"].str.lower() == "initial"].copy()
    lots = lots_on_block(first["bbl"], first["date"])
    size = lots.fillna(0).astype(int)
    first["block_lots"] = np.select([size == 0, size == 1, size <= 4],
                                    ["unknown lot", "1", "2-4"], "5+")
    first["land_use"] = first["bbl"].map(land_use_lookup(pluto)).fillna(NOT_MATCHED)
    first["borough"] = pd.to_numeric(first["boro_code"], errors="coerce").map(
        dict(zip([2, 3, 1, 4, 5], BOROUGHS))).fillna("Unknown")
    first["year"] = first["date"].dt.year
    return first.groupby(SITE_COLUMNS[:-1]).size().reset_index(name="n")


def load_sites(path: str | Path) -> pd.DataFrame:
    """Read the table made by scripts/build_inspection_sites.py and check its columns."""
    sites = pd.read_csv(path)
    missing = set(SITE_COLUMNS) - set(sites.columns)
    if missing:
        raise ValueError(f"{path} has no column(s) {sorted(missing)}")
    return sites[SITE_COLUMNS]


def composition(sites: pd.DataFrame, by: str) -> pd.DataFrame:
    """Share of each year's initial inspections, and the share finding rats, by site group.

    >>> s = pd.DataFrame({"year": [2019, 2019, 2019], "land_use": ["A", "A", "B"],
    ...                   "outcome": ["rat_activity", "passed", "passed"], "n": [1, 3, 4]})
    >>> composition(s, "land_use")[["share_pct", "activity_pct"]].to_numpy().tolist()
    [[50.0, 25.0], [50.0, 0.0]]
    """
    total = sites.groupby(["year", by])["n"].sum()
    active = (sites[sites["outcome"] == "rat_activity"].groupby(["year", by])["n"].sum()
              .reindex(total.index, fill_value=0))
    out = pd.DataFrame({"inspections": total})
    out["share_pct"] = total / total.groupby("year").transform("sum") * 100
    out["activity_pct"] = active / total * 100
    return out.reset_index()


def decompose_change(sites: pd.DataFrame, by: list[str], base_years: list[int],
                     year: int) -> dict[str, float]:
    """Split a change in the activity share into site mix and change within site groups.

    Kitagawa decomposition: ``mix`` is the change in each group's share of inspections
    times its average activity share, and ``within`` is the change in each group's
    activity share times its average share of inspections. They add up to the change
    (in percentage points) from the base years, pooled, to ``year``. A group found in
    only one of the periods uses its activity share from that period in both.

    >>> s = pd.DataFrame({"year": [1, 1, 1, 1, 2, 2, 2, 2], "g": list("aabb") * 2,
    ...                   "outcome": ["rat_activity", "passed"] * 4,
    ...                   "n": [10, 90, 40, 60, 5, 45, 60, 90]})
    >>> {k: round(v, 2) for k, v in decompose_change(s, ["g"], [1], 2).items()}
    {'base': 25.0, 'new': 32.5, 'change': 7.5, 'mix': 7.5, 'within': 0.0}
    """
    def shares(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
        n = frame.groupby(by)["n"].sum()
        hit = (frame[frame["outcome"] == "rat_activity"].groupby(by)["n"].sum()
               .reindex(n.index, fill_value=0))
        return n / n.sum(), hit / n * 100

    w0, r0 = shares(sites[sites["year"].isin(base_years)])
    w1, r1 = shares(sites[sites["year"] == year])
    groups = w0.index.union(w1.index)
    w0, w1 = w0.reindex(groups, fill_value=0.0), w1.reindex(groups, fill_value=0.0)
    r0, r1 = r0.reindex(groups), r1.reindex(groups)
    r0, r1 = r0.fillna(r1), r1.fillna(r0)
    base, new = float((w0 * r0).sum()), float((w1 * r1).sum())
    return {"base": base, "new": new, "change": new - base,
            "mix": float(((w1 - w0) * (r0 + r1) / 2).sum()),
            "within": float(((r1 - r0) * (w0 + w1) / 2).sum())}
