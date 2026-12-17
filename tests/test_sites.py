"""Tests for the inspected-site analysis (S3): tax lots, land use, earlier visits, mix."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ratsight import experiments, load, sites

ROOT = Path(__file__).resolve().parents[1]


def test_prior_history_matches_brute_force():
    rng = np.random.default_rng(4)
    n = 400
    bbl = pd.Series(rng.choice(["a", "b", "c", "d", None], n), dtype="object")
    date = pd.Series(pd.Timestamp("2015-01-01") + pd.to_timedelta(rng.integers(0, 3000, n), "D")
                     + pd.to_timedelta(rng.integers(8, 17, n), "h"))
    active = pd.Series(rng.random(n) < 0.2)
    out = sites.prior_history(bbl, date, active, window_days=100)
    day = date.dt.normalize()
    for i in range(n):
        if bbl[i] is None:
            assert out.loc[i].isna().all()
            continue
        gap = (day[i] - day).dt.days
        earlier = (bbl == bbl[i]) & (gap > 0) & (gap <= 100)
        assert out.loc[i, "visited"] == earlier.any()
        assert out.loc[i, "found"] == (earlier & active).any()


def test_land_use_lookup_skips_ambiguous_old_lots():
    pluto = pd.DataFrame({
        "bbl": ["1000010010", "1000010011", "1000010012"], "landuse": ["1", "5", "11"],
        # Lot 1 was split into two lots with different uses; lot 10 still exists.
        "appbbl": ["1000010001", "1000010001", "1000010010"]})
    use = sites.land_use_lookup(pluto)
    assert "1000010001" not in use.index
    assert use["1000010010"] == "1-2 family homes" and use.index.is_unique


def test_decomposition_adds_up_and_finds_pure_changes():
    def frame(year, sizes, rates):
        return [{"year": year, "g": g, "outcome": o, "n": n}
                for g, size, rate in zip("ab", sizes, rates)
                for o, n in (("rat_activity", round(size * rate)), ("passed", round(size * (1 - rate))))]
    s = pd.DataFrame(frame(1, (800, 200), (0.1, 0.5)) + frame(2, (200, 800), (0.1, 0.5))
                     + frame(3, (800, 200), (0.2, 0.6)) + frame(4, (500, 500), (0.3, 0.4)))
    only_mix = sites.decompose_change(s, ["g"], [1], 2)
    assert only_mix["within"] == pytest.approx(0) and only_mix["mix"] == pytest.approx(24)
    only_rate = sites.decompose_change(s, ["g"], [1], 3)
    assert only_rate["mix"] == pytest.approx(0) and only_rate["within"] == pytest.approx(10)
    both = sites.decompose_change(s, ["g"], [1, 2], 4)
    assert both["mix"] + both["within"] == pytest.approx(both["new"] - both["base"])


def test_summarize_sites_counts_each_initial_inspection_once():
    raw = pd.DataFrame({
        "inspection_date": ["2019-01-01T09:00:00.000", "2019-03-01T09:00:00.000",
                            "2020-06-01T09:00:00.000", "2020-06-01T10:00:00.000",
                            "2020-07-01T09:00:00.000"],
        "inspection_type": ["Initial", "Compliance", "Initial", "Initial", "Initial"],
        "result": ["Passed", "Failed for Rat Activity", "Failed for Rat Activity", "Passed", "Passed"],
        "boro_code": ["2", "2", "2", "2", None], "block": ["5"] * 5, "lot": ["1", "1", "1", "2", "1"]})
    pluto = pd.DataFrame({"bbl": ["2000050001"], "landuse": ["2"], "appbbl": [None]})
    out = sites.summarize_sites(raw, pluto)
    assert out["n"].sum() == 4  # the compliance visit is history only
    row = out[(out["year"] == 2020) & (out["land_use"] == "Apartment buildings")].iloc[0]
    assert row["history"] == "rats found before" and row["block_lots"] == "2-4"
    assert row["borough"] == "Bronx"
    unknown = out[out["borough"] == "Unknown"].iloc[0]
    assert unknown["history"] == unknown["block_lots"] == "unknown lot"
    assert unknown["land_use"] == sites.NOT_MATCHED


def test_load_sites_checks_columns(tmp_path):
    path = tmp_path / "sites.csv"
    path.write_text("year,n\n2020,1\n")
    with pytest.raises(ValueError, match="land_use"):
        sites.load_sites(path)


def test_site_table_matches_inspection_summary():
    """Both committed files count the same initial inspections."""
    table = sites.load_sites(ROOT / "data" / "inspection_sites.csv")
    insp = load.load_inspections(ROOT / "data" / "Rodent_Inspection_summary.csv")
    initial = insp[insp["kind"] == "initial"]
    for keys in (["year"], ["year", "outcome"]):
        a = table[table["year"] <= 2022].groupby(keys)["n"].sum()
        b = initial[initial["year"] <= 2022].groupby(keys)["n"].sum()
        assert (a - b).abs().max() <= 5


def test_s3_needs_site_table():
    ctx = experiments.Context(pd.DataFrame(), pd.DataFrame(), [2020], Path("."))
    with pytest.raises(ValueError, match="inspection_sites_csv"):
        experiments.run_experiment("s3_sites", ctx)


def test_lots_query_pages_in_fixed_order(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(
        "download_inspection_lots", ROOT / "scripts" / "download_inspection_lots.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    q = module.lots_query(pd.Timestamp("2020-01-01"), pd.Timestamp("2021-01-01"), offset=100)
    assert q["$order"] == ":id" and q["$offset"] == "100"
    assert "2021-01-01" in q["$where"] and "Compliance" in q["$where"]
