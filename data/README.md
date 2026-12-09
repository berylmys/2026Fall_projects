# Data

## Files in this folder

| File | Committed? | Source |
|---|---|---|
| `population_boroughs.csv` | yes | U.S. Census 2010 and 2020 borough populations, as published by NYC Department of City Planning: [2010 table PL-P5](https://www.nyc.gov/assets/planning/download/pdf/data-maps/nyc-population/census2010/t_pl_p5_nyc.pdf), [2020 redistricting presentation](https://www.nyc.gov/assets/districting/downloads/pdf/dcp-presentation-5-11-22.pdf) |
| `raw/Rat_Sightings.csv` | **no** (95 MB, git-ignored) | NYC Open Data, [Rat Sightings (3q43-55fe)](https://data.cityofnewyork.us/Social-Services/Rat-Sightings/3q43-55fe), 311 service requests |
| `raw/Rodent_Inspection_summary.csv` | **no** (git-ignored; make it with `scripts/download_inspections.py`) | NYC Open Data, [Rodent Inspection (p937-wjvj)](https://data.cityofnewyork.us/d/p937-wjvj), DOHMH. Counts by year, borough, ZIP code, inspection type and result, 1 Jan 2010 to 25 Jun 2023 |

## Getting the raw 311 data

**Option A: same snapshot as the original project (2010 to 25 June 2023).**
Copy `NYC Open Databases/Rat_Sightings.csv` (and optionally `Rats__Heat_Map.csv`)
from <https://github.com/federicodt/nyc-rat-health-problem> into `data/raw/`.
All example outputs in `outputs/` were produced from this snapshot.

**Option B: latest data.** Run

```bash
python scripts/download_data.py
```

This downloads the full current export into `data/raw/Rat_Sightings_latest.csv`.
Point `sightings_csv` in `config.yaml` at that file to re-run every experiment on
newer years.

## Getting the rodent inspection counts

The full Rodent Inspection dataset has millions of rows. The analysis only needs
counts, so the download script asks the Open Data API to do the counting. The file is not
committed; run this once after cloning:

```bash
python scripts/download_inspections.py            # default end date: 2023-06-25
```

This writes `data/raw/Rodent_Inspection_summary.csv`, one row per year, borough,
ZIP code, inspection type and result, with the number of inspections in `n`. Use
`--end` to change the end date if you move to newer 311 data.

## Notes

Do not open the 95 MB file in Excel. The code reads only 11 of the 38 columns,
so it loads in a few seconds with pandas.
