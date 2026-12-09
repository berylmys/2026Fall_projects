"""End-to-end tests: every experiment and the config-driven runner."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from ratsight import experiments, load, metrics, run


@pytest.fixture
def ctx(raw_df, population_path, inspections_path, tmp_path):
    df = load.clean_sightings(raw_df)
    return experiments.Context(df, load.load_population(population_path),
                               metrics.complete_years(df), tmp_path, seed=1, n_boot=50,
                               inspections=load.load_inspections(inspections_path))


@pytest.mark.parametrize("name", sorted(experiments.EXPERIMENTS))
def test_each_experiment_runs(ctx, name):
    params = {"h2_trend": {"baseline_end": 2017, "test_years": [2018, 2019]}}.get(name)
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
        "experiments": {"h1_per_capita": {}, "h3_seasonality": {},
                        "h5_repeats": {"windows": [30]}},
    }
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    results = run.main(["--config", str(cfg_path)])
    assert [r.key for r in results] == ["H1", "H3", "H5"]
    summary = (tmp_path / "out" / "summary.md").read_text()
    assert "identical records" in summary and "True" in summary
    assert (tmp_path / "out" / "tables" / "h1_per_capita.csv").exists()


def test_project_config_is_valid():
    cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "config.yaml").read_text())
    assert set(cfg["experiments"]) <= set(experiments.EXPERIMENTS)


def test_h6_finds_rising_activity_and_fixes_labels(ctx):
    res = experiments.run_experiment("h6_inspections", ctx, {"inspection_types": ["initial"]})
    annual = res.tables["h6_annual"]
    # Complete years are 2015-2019; the fake activity share is 10%, 12%, ... 18% (+ borough bonus).
    assert annual["year"].tolist() == [2015, 2016, 2017, 2018, 2019]
    trends = res.tables["h6_trends"].set_index("series")
    assert trends.loc["activity_pct", "slope_per_year"] == pytest.approx(2.0, abs=0.01)
    assert res.verdict.startswith("SUPPORTED")
    by_borough = res.tables["h6_by_borough"]
    assert by_borough["activity_pct"].idxmax() == "Manhattan"
    labels = res.tables["h6_original_labels"].set_index("method")["failed_share"]
    # The original's label is inflated by baiting/monitoring rows.
    assert labels.iloc[0] > labels.iloc[1]


def test_h6_needs_inspection_data(ctx):
    ctx.inspections = None
    with pytest.raises(ValueError, match="inspection data"):
        experiments.run_experiment("h6_inspections", ctx)


def test_runner_skips_h6_without_inspections(tmp_path, csv_path, population_path):
    cfg = {
        "data": {"sightings_csv": str(csv_path), "population_csv": str(population_path),
                 "inspections_csv": str(tmp_path / "missing.csv")},
        "output_dir": "out", "n_boot": 30,
        "experiments": {"h1_per_capita": {}, "h6_inspections": {}},
    }
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    results = run.main(["--config", str(cfg_path)])
    assert [r.key for r in results] == ["H1"]
    assert "Skipped h6_inspections" in (tmp_path / "out" / "summary.md").read_text()


def test_runner_runs_h6_with_inspections(tmp_path, csv_path, population_path, inspections_path):
    cfg = {
        "data": {"sightings_csv": str(csv_path), "population_csv": str(population_path),
                 "inspections_csv": str(inspections_path)},
        "output_dir": "out", "n_boot": 30,
        "experiments": {"h6_inspections": {"inspection_types": ["initial"]}},
    }
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    results = run.main(["--config", str(cfg_path)])
    assert [r.key for r in results] == ["H6"]
    assert (tmp_path / "out" / "figures" / "h6_inspections.png").exists()


def test_h6_baseline_period(ctx):
    res = experiments.run_experiment("h6_inspections", ctx,
                                     {"inspection_types": ["initial"], "baseline_end": 2017})
    trends = res.tables["h6_trends"]
    assert set(trends["years"]) == {"all years", "to 2017"}
    assert res.tables["h6_breaks"]["x"].tolist() == [2018, 2019]
    assert "(to 2017)" in res.verdict
