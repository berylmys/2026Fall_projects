# Data

## Files in this folder

| File | Committed? | Source |
|---|---|---|
| `population_boroughs.csv` | yes | U.S. Census 2010 and 2020 borough populations, as published by NYC Department of City Planning: [2010 table PL-P5](https://www.nyc.gov/assets/planning/download/pdf/data-maps/nyc-population/census2010/t_pl_p5_nyc.pdf), [2020 redistricting presentation](https://www.nyc.gov/assets/districting/downloads/pdf/dcp-presentation-5-11-22.pdf) |
| `sample/Rat_Sightings_sample.csv` | yes (1.8 MB) | 5% random sample of `raw/Rat_Sightings.csv` (11 columns), made by `scripts/make_sample.py`. Used by `config_sample.yaml` |
| `raw/Rat_Sightings.csv` | **no** (95 MB, git-ignored) | NYC Open Data, [Rat Sightings (3q43-55fe)](https://data.cityofnewyork.us/Social-Services/Rat-Sightings/3q43-55fe), 311 service requests |
| `population_modzcta.csv` | yes | NYC DOHMH, [Modified ZIP Code Tabulation Areas (pri4-ifjk)](https://data.cityofnewyork.us/d/pri4-ifjk): the ZIP codes in each of 177 areas and their population estimate (`pop_est`, 2014–2018 ACS 5-year). Used for the per-resident Gini in H3 |
| `Rodent_Inspection_summary.csv` | yes (1.2 MB; recreate with `scripts/download_inspections.py`) | NYC Open Data, [Rodent Inspection (p937-wjvj)](https://data.cityofnewyork.us/d/p937-wjvj), DOHMH. Counts by year, borough, ZIP code, inspection type and result, 1 Jan 2010 to 25 Jun 2023 |
| `inspection_sites.csv` | yes (1.2 MB; recreate with the two scripts below) | Initial inspections counted by year, borough, land use, earlier visits to the lot, lots inspected on the block that day and outcome. Built from Rodent Inspection (p937-wjvj) and [PLUTO (64uk-42ks)](https://data.cityofnewyork.us/d/64uk-42ks), version 26v3. Used by S3 |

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
counts, so the download script asks the Open Data API to do the counting. The
resulting summary is small, so it is committed as `data/Rodent_Inspection_summary.csv`
and H4 runs after cloning. To rebuild it:

```bash
python scripts/download_inspections.py            # default end date: 2023-06-25
```

This writes `data/Rodent_Inspection_summary.csv`, one row per year, borough,
ZIP code, inspection type and result, with the number of inspections in `n`. Use
`--end` to change the end date if you move to newer 311 data.

## Getting the inspected sites (S3)

```bash
python scripts/download_inspection_lots.py    # about 2 million inspections + PLUTO land use
python scripts/build_inspection_sites.py      # writes data/inspection_sites.csv
```

The first script saves both files in `raw/` (git-ignored). The inspection records have no
site type, so it is added by joining the tax lot (borough, block, lot) to PLUTO.
PLUTO describes lots as they are now; lots that were later merged, split or turned into
condominiums are matched through PLUTO's `appbbl` (the earlier lot number).

## Notes

Do not open the 95 MB file in Excel. The code reads only 11 of the 38 columns,
so it loads in a few seconds with pandas.
