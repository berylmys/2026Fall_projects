"""End-to-end tests: every experiment and the config-driven runner."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from ratsight import experiments, load, metrics, run, sites

S3_PARAMS = {"base_years": [2015, 2016], "new_years": [2018, 2019], "early_years": [2015],
             "first_year": 2015}


@pytest.fixture
def ctx(raw_df, population_path, inspections_path, sites_path, tmp_path):
    df = load.clean_sightings(raw_df)
    return experiments.Context(df, load.load_population(population_path),
                               metrics.complete_years(df), tmp_path, seed=1, n_boot=50,
                               inspections=load.load_inspections(inspections_path),
                               inspection_sites=sites.load_sites(sites_path))


@pytest.mark.parametrize("name", sorted(experiments.EXPERIMENTS))
def test_each_experiment_runs(ctx, name):
    params = {"h2_trend": {"baseline_end": 2017, "test_years": [2018, 2019]},
              "s3_sites": S3_PARAMS}.get(name)
    result = experiments.run_experiment(name, ctx, params)
    assert result.verdict
    assert result.tables
    for fig in result.figures:
        assert Path(fig).exists()


def test_h2_finds_increase(ctx):
    res = experiments.run_experiment(
        "h2_trend", ctx, {"baseline_end": 2017, "test_years": [2018, 2019]})
    trends = res.tables["h2_trends"].set_index("series")
    assert trends.loc["complaints", "slope_low"] > 0


def test_unknown_experiment(ctx):
    with pytest.raises(KeyError):
        experiments.run_experiment("h99", ctx)


def test_runner_end_to_end(tmp_path, csv_path, population_path):
    cfg = {
        "data": {"sightings_csv": str(csv_path), "population_csv": str(population_path),
                 "duplicate_check_csv": str(csv_path)},
        "output_dir": "out",
        "years": "complete",
        "n_boot": 30,
        "experiments": {"h1_per_capita": {}, "s1_seasonality": {},
                        "s2_repeats": {"windows": [30]}},
    }
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    results = run.main(["--config", str(cfg_path)])
    assert [r.key for r in results] == ["H1", "S1", "S2"]
    summary = (tmp_path / "out" / "summary.md").read_text()
    assert "identical records" in summary and "True" in summary
    assert (tmp_path / "out" / "tables" / "h1_per_capita.csv").exists()


def test_project_config_is_valid():
    cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "config.yaml").read_text())
    assert set(cfg["experiments"]) <= set(experiments.EXPERIMENTS)


def test_h4_finds_rising_activity_and_fixes_labels(ctx):
    res = experiments.run_experiment("h4_inspections", ctx, {"inspection_types": ["initial"]})
    annual = res.tables["h4_annual"]
    # Complete years are 2015-2019; the fake activity share is 10%, 12%, ... 18% (+ borough bonus).
    assert annual["year"].tolist() == [2015, 2016, 2017, 2018, 2019]
    trends = res.tables["h4_trends"].set_index("series")
    assert trends.loc["activity_pct", "slope_per_year"] == pytest.approx(2.0, abs=0.01)
    assert res.verdict.startswith(("SUPPORTED", "PARTLY SUPPORTED"))
    by_borough = res.tables["h4_by_borough"]
    assert by_borough["activity_pct"].idxmax() == "Manhattan"
    labels = res.tables["h4_original_labels"].set_index("method")["failed_share"]
    # The original's label is inflated by baiting/monitoring rows.
    assert labels.iloc[0] > labels.iloc[1]


def test_h4_needs_inspection_data(ctx):
    ctx.inspections = None
    with pytest.raises(ValueError, match="inspection data"):
        experiments.run_experiment("h4_inspections", ctx)


def test_runner_skips_h4_without_inspections(tmp_path, csv_path, population_path):
    cfg = {
        "data": {"sightings_csv": str(csv_path), "population_csv": str(population_path),
                 "inspections_csv": str(tmp_path / "missing.csv")},
        "output_dir": "out", "n_boot": 30,
        "experiments": {"h1_per_capita": {}, "h4_inspections": {}},
    }
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    results = run.main(["--config", str(cfg_path)])
    assert [r.key for r in results] == ["H1"]
    assert "Skipped h4_inspections" in (tmp_path / "out" / "summary.md").read_text()


def test_runner_runs_h4_with_inspections(tmp_path, csv_path, population_path, inspections_path):
    cfg = {
        "data": {"sightings_csv": str(csv_path), "population_csv": str(population_path),
                 "inspections_csv": str(inspections_path)},
        "output_dir": "out", "n_boot": 30,
        "experiments": {"h4_inspections": {"inspection_types": ["initial"]}},
    }
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    results = run.main(["--config", str(cfg_path)])
    assert [r.key for r in results] == ["H4"]
    assert (tmp_path / "out" / "figures" / "h4_inspections.png").exists()


def test_h4_baseline_period(ctx):
    res = experiments.run_experiment("h4_inspections", ctx,
                                     {"inspection_types": ["initial"], "baseline_end": 2017})
    trends = res.tables["h4_trends"]
    assert set(trends["years"]) == {"all years", "to 2017"}
    assert res.tables["h4_breaks"]["x"].tolist() == [2018, 2019]
    assert "(to 2017)" in res.verdict


def test_h2_verdict_is_about_the_trend(ctx):
    res = experiments.run_experiment(
        "h2_trend", ctx, {"baseline_end": 2017, "test_years": [2018, 2019]})
    # Fake data rise every year, so the per-capita trend is clearly upward.
    assert res.verdict.startswith("SUPPORTED")
    assert "year-to-year steps" in res.verdict


def test_h4_relative_growth_rule(ctx):
    trends_cols = {"pct_per_year"}
    loose = experiments.run_experiment("h4_inspections", ctx, {"similar_ratio": 0.0})
    strict = experiments.run_experiment("h4_inspections", ctx, {"similar_ratio": 1000.0})
    assert trends_cols <= set(loose.tables["h4_trends"].columns)
    assert loose.verdict.startswith("SUPPORTED")
    assert strict.verdict.startswith("PARTLY SUPPORTED")


def test_h3_reproduces_original_heatmap_bug(ctx):
    res = experiments.run_experiment("h3_concentration", ctx, {"map_years": [2015, 2017, 2019]})
    maps = res.tables["h3_original_maps"]
    n2015 = int((ctx.sightings["year"] == 2015).sum())
    n2017 = int((ctx.sightings["year"] == 2017).sum())
    # The middle map shows the first year's points twice, not its own year's.
    assert maps.loc["2017", "layers"] == 2
    assert maps.loc["2017", "points_shown"] == 2 * n2015
    assert maps.loc["2017", "points_that_year"] == n2017
    assert "2015 points twice" in res.verdict


def test_h3_skips_map_table_when_years_missing(ctx):
    res = experiments.run_experiment("h3_concentration", ctx)  # default 2010/2016/2022
    assert "h3_original_maps" not in res.tables


def test_s3_attributes_a_pure_mix_change_to_the_mix(ctx):
    res = experiments.run_experiment("s3_sites", ctx, S3_PARAMS)
    parts = res.tables["s3_decomposition"].set_index(["grouped_by", "year"])
    row = parts.loc[("earlier visits", 2019)]
    assert row["change"] > 5 and row["within"] == pytest.approx(0, abs=0.01)
    # Land use never changes here, so on its own it explains nothing.
    assert parts.loc[("land use", 2019), "mix"] == pytest.approx(0, abs=0.01)
    assert res.verdict.startswith("SUPPORTED")


def test_runner_skips_s3_without_site_table(tmp_path, csv_path, population_path):
    cfg = {"data": {"sightings_csv": str(csv_path), "population_csv": str(population_path),
                    "inspection_sites_csv": str(tmp_path / "missing.csv")},
           "output_dir": str(tmp_path / "out"), "n_boot": 20,
           "experiments": {"s2_repeats": {}, "s3_sites": S3_PARAMS}}
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    assert [r.key for r in run.main(["--config", str(cfg_path)])] == ["S2"]
