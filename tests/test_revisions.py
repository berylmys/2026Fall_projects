"""Tests for the changes made after peer review: population sensitivity (H1),
per-resident concentration (H3), the H4 decision rule and the committed sample data."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from ratsight import experiments, load, metrics, run, stats

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def zip_population() -> pd.DataFrame:
    """Seven fake areas for the seven fake ZIP codes, with very different populations."""
    rows = [{"zip": f"{10001 + i}", "area": f"{10001 + i}", "population": 1000 * (i + 1)}
            for i in range(7)]
    return pd.DataFrame(rows)


@pytest.fixture
def ctx(raw_df, population_path, inspections_path, tmp_path, zip_population):
    df = load.clean_sightings(raw_df)
    return experiments.Context(df, load.load_population(population_path),
                               metrics.complete_years(df), tmp_path, seed=1, n_boot=50,
                               inspections=load.load_inspections(inspections_path),
                               zip_population=zip_population)


# H1 -----------------------------------------------------------------------------------

def test_population_sensitivity_uses_each_census(population_path):
    anchors = load.load_population(population_path)
    totals = {b: 1000 for b in load.BOROUGHS}
    sens = experiments.population_sensitivity(totals, anchors, list(range(2010, 2023)))
    pop10 = anchors[anchors["year"] == 2010].set_index("borough")["population"]
    pop20 = anchors[anchors["year"] == 2020].set_index("borough")["population"]
    assert sens.loc["Bronx", "census_2010_rate"] == pytest.approx(1000 / pop10["Bronx"] * 1e4)
    assert sens.loc["Bronx", "census_2020_rate"] == pytest.approx(1000 / pop20["Bronx"] * 1e4)
    # The interpolated population lies between the two censuses.
    assert (sens["census_2020_rate"] <= sens["interpolated_rate"]).all()
    assert (sens["interpolated_rate"] <= sens["census_2010_rate"]).all()


def test_population_carried_forward_after_2020(population_path):
    anchors = load.load_population(population_path)
    pop = load.population_by_year(anchors, [2020, 2021, 2022]).pivot(
        index="year", columns="borough", values="population")
    assert (pop.loc[2021] == pop.loc[2020]).all() and (pop.loc[2022] == pop.loc[2020]).all()


def test_h1_reports_population_sensitivity(ctx):
    res = experiments.run_experiment("h1_per_capita", ctx)
    sens = res.tables["h1_population_sensitivity"]
    assert {"census_2010_rank", "census_2020_rank", "interpolated_rank"} <= set(sens.columns)
    assert "population" in res.verdict


# H3 -----------------------------------------------------------------------------------

def test_weighted_gini_is_zero_when_complaints_follow_population():
    pops = np.array([100, 400, 2500])
    assert metrics.weighted_gini(pops * 3, pops) == pytest.approx(0.0)
    assert metrics.weighted_gini([5, 5, 5], [1, 1, 1]) == pytest.approx(metrics.gini([5, 5, 5]))
    # Equal counts in unequal areas are uneven per resident.
    assert metrics.weighted_gini([10, 10, 10], pops) > 0.2


def test_weighted_gini_ignores_empty_areas():
    assert metrics.weighted_gini([3, 6, 99], [1, 2, 0]) == pytest.approx(0.0)


def test_load_zip_population_groups_zips(tmp_path):
    path = tmp_path / "modzcta.csv"
    path.write_text('modzcta,zcta,pop_est\n10001,"10001, 10119",500\n11211,11211,900\n'
                    '99999,99999,0\n')
    out = load.load_zip_population(path)
    assert dict(zip(out["zip"], out["area"])) == {
        "10001": "10001", "10119": "10001", "11211": "11211", "11249": "11211"}
    assert out.groupby("area")["population"].first().to_dict() == {"10001": 500, "11211": 900}


def test_project_zip_population_covers_city():
    out = load.load_zip_population(ROOT / "data" / "population_modzcta.csv")
    total = out.drop_duplicates("area")["population"].sum()
    assert out["area"].nunique() == 177
    assert 8_000_000 < total < 9_000_000


def test_per_capita_concentration_counts_unmatched(ctx, zip_population):
    df = ctx.sightings.copy()
    df.loc[df.index[:5], "Incident Zip"] = "10199"  # not in the fake areas
    pc, counts = metrics.per_capita_concentration_by_year(df, zip_population, ctx.years)
    assert pc["unmatched"].sum() == int((df.loc[df.index[:5], "year"].isin(ctx.years)).sum())
    assert list(counts.columns) == list(zip_population["area"])
    assert (pc["matched"] + pc["unmatched"]).tolist() == \
        df[df["year"].isin(ctx.years)].groupby("year").size().tolist()


def test_h3_adds_per_capita_gini(ctx):
    res = experiments.run_experiment("h3_concentration", ctx, {"map_years": [2015, 2017, 2019]})
    pc = res.tables["h3_per_capita"]
    assert pc["year"].tolist() == ctx.years
    assert (pc["gini_pc_low"] <= pc["gini_pc"] + 1e-9).all()
    assert (pc["gini_pc"] <= pc["gini_pc_high"] + 1e-9).all()
    # Fake ZIP codes get similar counts but populations from 1,000 to 7,000.
    assert (pc["gini_pc"] > 0.2).all()
    assert "Per resident" in res.verdict
    assert res.hypothesis.startswith("Complaint reports")


def test_h3_without_zip_population(ctx):
    ctx.zip_population = None
    res = experiments.run_experiment("h3_concentration", ctx, {"map_years": [2015, 2017, 2019]})
    assert "h3_per_capita" not in res.tables
    assert "Per resident" not in res.verdict


# H4 -----------------------------------------------------------------------------------

def test_h4_default_rule_is_about_direction(ctx):
    res = experiments.run_experiment("h4_inspections", ctx)
    t = res.tables["h4_trends"].set_index(["series", "years"])
    act, comp = t.loc[("activity_pct", "all years")], t.loc[("complaints_per_100k", "all years")]
    for row in (act, comp):
        assert row.pct_low <= row.pct_per_year <= row.pct_high
    both_rise = act.slope_low > 0 and comp.slope_low > 0
    expected = "SUPPORTED IN DIRECTION" if both_rise else "NOT SUPPORTED"
    assert res.verdict.split(" (")[0] == expected
    diff = res.tables["h4_growth_difference"].set_index("years").loc["all years"]
    assert diff["low"] <= diff["complaints_minus_activity_pct_per_year"] <= diff["high"]
    assert diff["complaints_minus_activity_pct_per_year"] == pytest.approx(
        comp.pct_per_year - act.pct_per_year, abs=1e-3)
    assert "Complaint growth minus inspection-share growth" in res.verdict


def test_growth_difference_detects_faster_series():
    x = np.arange(2010, 2020)
    fast, slow = 100 + 10 * (x - 2010), 100 + 1 * (x - 2010)
    est, lo, hi = stats.growth_difference_ci(x, fast, slow, n_boot=300, seed=2)
    assert lo > 0 and est > 0
    est, lo, hi = stats.growth_difference_ci(x, slow, slow, n_boot=300, seed=2)
    assert est == pytest.approx(0.0) and lo <= 0 <= hi


def test_project_config_has_no_fixed_ratio():
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    assert "similar_ratio" not in cfg["experiments"]["h4_inspections"]


# Committed data ----------------------------------------------------------------------

def test_inspection_summary_is_committed():
    insp = load.load_inspections(ROOT / "data" / "Rodent_Inspection_summary.csv")
    assert insp["year"].min() == 2010 and insp["year"].max() == 2023


def test_sample_config_runs_everything(tmp_path):
    cfg = yaml.safe_load((ROOT / "config_sample.yaml").read_text())
    for key, value in cfg["data"].items():
        cfg["data"][key] = str(ROOT / value)
    cfg["output_dir"] = str(tmp_path / "out")
    cfg["n_boot"] = 20
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    results = run.main(["--config", str(cfg_path)])
    assert [r.key for r in results] == ["H1", "H2", "H3", "H4", "S1", "S2", "S3"]
    assert "h3_per_capita" in results[2].tables


# per_capita_rates ---------------------------------------------------------------------

def test_per_capita_rates_raises_on_missing_population(population_path):
    pop = load.population_by_year(load.load_population(population_path), [2015, 2016])
    counts = pd.DataFrame({"year": [2015, 2016, 2017], "Borough": ["Queens"] * 3,
                           "count": [5, 6, 7]})
    with pytest.raises(ValueError, match="Queens 2017"):
        metrics.per_capita_rates(counts, pop)
    # All matched: every count row is kept, extra population rows are ignored.
    out = metrics.per_capita_rates(counts.iloc[:1], pop)
    assert len(out) == 1 and out["rate"].iloc[0] == pytest.approx(
        5 / pop.query("borough == 'Queens' and year == 2015")["population"].iloc[0] * 1e4)


def test_per_capita_rates_rejects_duplicate_population(population_path):
    pop = load.population_by_year(load.load_population(population_path), [2015])
    counts = pd.DataFrame({"year": [2015], "Borough": ["Queens"], "count": [5]})
    with pytest.raises(pd.errors.MergeError):
        metrics.per_capita_rates(counts, pd.concat([pop, pop]))
