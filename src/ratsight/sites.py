"""Find which inspections went to lots where rats had already been found.

The inspection records identify each property by its tax lot (BBL: borough, block, lot).
The lot and the date show whether an earlier inspection of the same lot found rats.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ratsight.load import classify_inspection

SITE_COLUMNS: list[str] = ["year", "rat_record", "outcome", "n"]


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


def found_before(bbl: pd.Series, date: pd.Series, active: pd.Series,
                 window_days: int = 730) -> pd.Series:
    """Did an inspection of the same lot find rats in the ``window_days`` before this one?

    Inspections on the same day do not count as earlier, and rows with no BBL are False.
    A fixed window keeps years comparable: without one, later years would have more lots
    with a record only because there are more earlier years to look back on.

    >>> d = pd.Series(pd.to_datetime(["2015-01-01", "2015-06-01", "2018-01-01", "2015-06-01"]))
    >>> found_before(pd.Series(["a", "a", "a", "b"]), d,
    ...              pd.Series([True, False, False, False])).tolist()
    [False, True, False, False]
    """
    day = pd.to_datetime(date).dt.normalize()
    df = pd.DataFrame({"bbl": bbl, "day": day, "active": active.astype(bool)})
    known = df[df["bbl"].notna()]
    per_day = (known.groupby(["bbl", "day"], as_index=False)["active"].max()
               .sort_values(["bbl", "day"]))
    # Carry the last positive date forward, then shift so today's result stays out.
    last = per_day["day"].where(per_day["active"]).groupby(per_day["bbl"]).ffill()
    last = last.groupby(per_day["bbl"]).shift()
    per_day["found"] = (per_day["day"] - last) <= pd.Timedelta(days=window_days)
    merged = known[["bbl", "day"]].merge(per_day[["bbl", "day", "found"]],
                                         on=["bbl", "day"], how="left")
    merged.index = known.index
    return merged["found"].reindex(df.index, fill_value=False).astype(bool)


def summarize_sites(inspections: pd.DataFrame, window_days: int = 730) -> pd.DataFrame:
    """Count initial visits by year, recent rat history, and inspection result.

    ``rat_record`` is true when rats were found at the same lot in the ``window_days``
    before. Use earlier compliance visits to find rat history. Count only initial visits.
    """
    df = inspections.copy()
    df["date"] = pd.to_datetime(df["inspection_date"])
    df["year"] = df["date"].dt.year
    df["outcome"] = [classify_inspection(t, r)
                     for t, r in zip(df["inspection_type"], df["result"])]
    bbl = make_bbl(df["boro_code"], df["block"], df["lot"])
    df["rat_record"] = found_before(bbl, df["date"], df["outcome"] == "rat_activity", window_days)
    first = df[df["inspection_type"].str.lower() == "initial"]
    return first.groupby(SITE_COLUMNS[:-1]).size().reset_index(name="n")


def load_sites(path: str | Path) -> pd.DataFrame:
    """Read the table made by scripts/build_inspection_sites.py and check its columns."""
    sites = pd.read_csv(path)
    missing = set(SITE_COLUMNS) - set(sites.columns)
    if missing:
        raise ValueError(f"{path} has no column(s) {sorted(missing)}")
    return sites[SITE_COLUMNS]


def composition(sites: pd.DataFrame, by: str = "rat_record") -> pd.DataFrame:
    """Share of each year's initial inspections, and the share finding rats, by group.

    >>> s = pd.DataFrame({"year": [2019, 2019, 2019], "rat_record": [True, True, False],
    ...                   "outcome": ["rat_activity", "passed", "passed"], "n": [1, 3, 4]})
    >>> composition(s)[["share_pct", "activity_pct"]].to_numpy().tolist()
    [[50.0, 0.0], [50.0, 25.0]]
    """
    total = sites.groupby(["year", by])["n"].sum()
    active = (sites[sites["outcome"] == "rat_activity"].groupby(["year", by])["n"].sum()
              .reindex(total.index, fill_value=0))
    out = pd.DataFrame({"inspections": total})
    out["share_pct"] = total / total.groupby("year").transform("sum") * 100
    out["activity_pct"] = active / total * 100
    return out.reset_index()


def decompose_change(sites: pd.DataFrame, base_years: list[int], year: int,
                     by: str = "rat_record") -> dict[str, float]:
    """Split a change in the activity share into site mix and change within groups.

    The Kitagawa method gives two numbers. For ``mix``, multiply each group's change
    in share of visits by its average detection rate. For ``within``, multiply the
    change in detection rate by the group's average share of visits. They add up to the change
    (in percentage points) from the base years, pooled, to ``year``. A group found in
    only one of the periods uses its activity share from that period in both.

    >>> s = pd.DataFrame({"year": [1, 1, 1, 1, 2, 2, 2, 2], "g": list("aabb") * 2,
    ...                   "outcome": ["rat_activity", "passed"] * 4,
    ...                   "n": [10, 90, 40, 60, 5, 45, 60, 90]})
    >>> {k: round(v, 2) for k, v in decompose_change(s, [1], 2, by="g").items()}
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
