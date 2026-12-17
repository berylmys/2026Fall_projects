"""Run notebooks/report.ipynb from top to bottom on the synthetic test data.

This checks that the notebook has no hidden state: it must run cleanly in a
fresh kernel, in order. Skipped if nbformat/nbclient/ipykernel are not installed.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import yaml

nbformat = pytest.importorskip("nbformat")
nbclient = pytest.importorskip("nbclient")
pytest.importorskip("ipykernel")

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "report.ipynb"


def test_notebook_runs_top_to_bottom(tmp_path, csv_path, population_path, inspections_path,
                                     sites_path, monkeypatch):
    cfg = {
        "data": {"sightings_csv": str(csv_path), "population_csv": str(population_path),
                 "inspections_csv": str(inspections_path),
                 "inspection_sites_csv": str(sites_path)},
        "output_dir": "out",
        "years": "complete",
        "seed": 1,
        "n_boot": 30,
        "experiments": {
            "h1_per_capita": {"per": 10000},
            "h2_trend": {"per": 100000, "repeat_window_days": 30,
                         "baseline_end": 2017, "test_years": [2018, 2019]},
            "h3_concentration": {"unit": "Incident Zip", "top_fraction": 0.1,
                                 "map_years": [2015, 2017, 2019]},
            "h4_inspections": {"inspection_types": ["initial"], "baseline_end": 2017},
            "s3_sites": {"base_years": [2015, 2016], "new_years": [2018, 2019],
                         "early_years": [2015], "first_year": 2015},
        },
    }
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))

    # The kernel is a separate process: pass the config and the package path through env vars.
    monkeypatch.setenv("RATSIGHT_CONFIG", str(cfg_path))
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(
        [str(ROOT / "src"), os.environ.get("PYTHONPATH", "")]))
    monkeypatch.setenv("MPLBACKEND", "Agg")

    nb = nbformat.read(NOTEBOOK, as_version=4)
    client = nbclient.NotebookClient(
        nb, timeout=300, kernel_name="python3",
        resources={"metadata": {"path": str(NOTEBOOK.parent)}})
    client.execute()  # raises CellExecutionError if any cell fails

    out = tmp_path / "out"
    for name in ["h1_per_capita", "h2_trends", "h3_concentration", "h4_annual",
                 "s3_decomposition"]:
        assert (out / "tables" / f"{name}.csv").exists()
    assert (out / "figures" / "h1_per_capita.png").exists()
    assert (out / "figures" / "h4_inspections.png").exists()
