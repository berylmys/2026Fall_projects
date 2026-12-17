# Are rat sightings getting worse in NYC?

**IS597PR Final Project · Type I: critique and improvement of a published analysis**

Author: Youlin Wei

I went back to the NYC 311 data used in *New York City Rats Health Problem* to see what changes when I fix the original calculations. The [report notebook](notebooks/report.ipynb) walks through the four hypotheses below using the same snapshot of 220,517 complaints from January 2010 through June 2023, plus the Health Department's rodent inspection results for the same period. The annual trend and ZIP-code comparisons use the complete years, 2010–2022.

## Hypotheses and results

Each hypothesis tests one part of the original analysis. The IDs match the code, `config.yaml` and the files in `outputs/`.

| | Original claim | Hypothesis | Result |
|---|---|---|---|
| **H1** | Brooklyn has the most complaints per capita | Fixing the per-capita calculation changes the borough ranking | **Supported.** The original divided the Bronx's complaint total by Manhattan's population and mixed 2010 and 2020 census figures. Corrected, Manhattan comes first, ahead of Brooklyn. The order is the same with the 2010 census, the 2020 census or the interpolated populations. |
| **H2** | The problem is "getting worse year after year" | Complaints per 100,000 residents trend upward from 2010 to 2022, even after grouping repeat reports | **Supported.** The rate rose by about 13.7 per 100,000 residents a year (95% CI 7.0 to 17.3), and by 9.5 a year after grouping repeat reports (about 19% of reports). The rise was not steady: it went up in 8 of 12 year-to-year comparisons and fell from 2017 to 2020. |
| **H3** | Rats have "spread" and complaints are "more homogeneous" | Complaint reports became more evenly spread across ZIP codes (the Gini coefficient falls) | **Not supported.** The Gini of complaint counts rose slightly, from 0.550 in 2010 to 0.571 in 2022. Per resident (ZIP-code areas weighted by population), it also rose, from 0.364 to 0.399. Complaint reports became a little more concentrated, not more spread out. The original's "2016" heat map shows the 2010 complaints twice (20,918 points in two identical layers), so its maps could not show a change between those years. |
| **H4** | Inspection results back up the complaints (pass/fail by borough, inspections next to complaints) | The share of inspections finding rat activity rises along with the complaint rate | **Supported in direction only.** From 2010 to 2019, the share of initial inspections finding rat activity rose from 11.0% to 12.8%, about 2.2% a year in relative terms (95% CI 0.6% to 3.8%), so inspections also point upward. The complaint rate rose about 6.5% a year, and the difference, estimated directly, is 4.2 points of % a year (bootstrap 95% CI 1.1 to 10.6): complaints rose significantly faster. The share jumped in 2020–2022, when the number of inspections dropped sharply; in 2020 most of the jump came from inspecting different sites, in 2021–22 most of it did not (see S3 below). The original counted baiting and clean-up visits as failed inspections (40% "failed"); counting only real inspections, rat activity was found in 17%. |

Overall, complaint reports did rise, and inspectors found rat activity a little more often, but the evidence that rats became more common is weaker than the original suggests, and the "spread" claim does not hold up.

**Why did the inspection share jump after 2019? (S3)** The inspection records do not say what kind of site was visited, so I added it from the tax lot: land use from PLUTO (98% of inspections matched), whether rats had been found at the same lot in the two years before, and how many lots were inspected on the same block that day. Compared with 2015–2019, when 12.3% of initial inspections found rats:

| | Share finding rats | Rise | From a different mix of sites | From finding rats more often at similar sites |
|---|---|---|---|---|
| 2020 | 19.8% | 7.5 points | 5.8 (77%) | 1.7 |
| 2021 | 28.8% | 16.4 points | 6.7 (41%) | 9.7 |
| 2022 | 23.2% | 10.9 points | 3.1 (29%) | 7.7 |

So the 2020 jump is mostly about where inspectors went. Lots where rats had been found before rose from 22% to 29% of inspections, and visits to a single lot on a block rose from 12% to 23%, as visits covering five or more lots on a block fell from 82% to 67%. Repeat visits in general barely changed (77% to 81%), and land use hardly matters (0.4 points in 2020). The higher shares in 2021 and 2022 are mostly not explained by the sites I can describe.

Two smaller errors are checked as supplementary experiments and described in the [critique](docs/critique.md): the monthly averages (S1, the peak moves from June to July once corrected) and the effect of repeat complaints at the same address (S2).

## What the results can and cannot show

None of the data count rats. 311 records show how often people **reported** rat sightings, and changes in reporting habits, app use and neighborhood populations all affect those counts. Inspection results come from properties chosen for inspection, often because of a complaint or an earlier problem, so the share finding rat activity describes inspected properties, not the whole city. S3 shows that the mix of inspected sites does change. It also affects the smaller rise before 2020 that H4 relies on: 1.2 of the 2.6 points gained from 2012–13 to 2019 come from the mix of sites. The findings are about reports and inspection results; they are consistent with, but do not prove, a change in the rat population.

## Assumptions and choices

- **Borough populations (H1, H2, H4).** Only the 2010 and 2020 censuses are used. For 2011–2019 each borough's population is interpolated on a straight line between them (`load.population_by_year`, using `np.interp`); for 2021 and later the 2020 count is carried forward. Census estimates show NYC losing residents in 2021, so rates for 2021–22 may be slightly understated. H1 checks this choice: `outputs/tables/h1_population_sensitivity.csv` ranks the boroughs with the 2010 count, the 2020 count and the interpolated average, and the order is the same in all three.
- **ZIP-code populations (H3).** The per-resident Gini uses NYC DOHMH's Modified ZIP Code Tabulation Areas (MODZCTA, 177 areas), which join business and single-building ZIP codes to the residential area around them, with their 2014–2018 ACS population estimates (`data/population_modzcta.csv`). The estimates cover one period, so this measure holds population fixed across years. ZIP 11249 is counted with 11211, which it was split from. Complaints with non-residential ZIP codes (17 in 2010–2022) are left out.
- **H4 decision rule.** There is no tuning constant. H4 is "supported in direction" when both the inspection share and the complaint rate rise (95% interval of the Theil-Sen slope above zero), and "not supported" otherwise. Pace is reported separately: the difference in relative growth (complaints minus inspection share, % a year) is estimated directly, with a bootstrap interval that resamples years in pairs (`outputs/tables/h4_growth_difference.csv`). Showing that the two rose at the same pace would need an equivalence test with a margin fixed in advance; the project does not claim that. An earlier version required the inspection share to grow at least half as fast as complaints (`similar_ratio = 0.5`); that cut-off had no clear justification and was removed.
- **Inspected sites (S3).** A fixed two-year look-back keeps years comparable, so results start in 2012. Land use is from the current PLUTO release (26v3), not from the inspection date. The records do not say whether a visit followed a 311 complaint or was part of a planned sweep, so the number of lots inspected on the block that day stands in for it. Anything not measured counts as "similar sites". Having found rats before is partly a result of there being more rats, so for 2021–22 and for the rise before 2020 the mix part may include some real increase.

## Run the notebook

From this project folder, install the package and the notebook dependencies:

```bash
python -m pip install -e ".[dev]"
```

Put the original `Rat_Sightings.csv` in `data/raw/`, as described in the [data instructions](data/README.md). The rodent inspection counts and the population files are already in `data/`. Then open the notebook and choose **Kernel → Restart & Run All**.

```bash
jupyter lab notebooks/report.ipynb
```

The notebook reads [config.yaml](config.yaml) and calls the analysis functions in `src/ratsight/`. To run the full set of configured experiments, including the supplementary checks S1 to S3, use the command-line runner. It writes results to `outputs/`.

```bash
python -m ratsight.run --config config.yaml
python -m pytest
```

The tests include a run of the report in a fresh kernel with a small synthetic dataset.

**Without the 95 MB file.** `data/sample/Rat_Sightings_sample.csv` is a 5% random sample of the 311 records (about 11,000 rows, made by `scripts/make_sample.py`). It runs every experiment, including H4:

```bash
python -m ratsight.run --config config_sample.yaml      # writes to outputs_sample/
RATSIGHT_CONFIG=config_sample.yaml jupyter lab notebooks/report.ipynb
```

Counts in the sample are about 1/20 of the real ones, so use it to check the code runs, and quote results from the full data.

## Where to look next

- [Detailed critique](docs/critique.md) points to the relevant cells in the original notebook.
- [Example results](outputs/summary.md) include the figures and a summary of the full command-line run.
- [experiments.py](src/ratsight/experiments.py) connects the data, calculations, and figures for each experiment.

## Sources


- Original analysis: Federico D.T. (2023). *New York City Rats Health Problem.*
  <https://github.com/federicodt/nyc-rat-health-problem>. The functions in
  `src/ratsight/original.py` re-implement its calculations to demonstrate the
  errors. No other code was copied.
- NYC Open Data. *Rat Sightings* (311 Service Requests), dataset 3q43-55fe.
  <https://data.cityofnewyork.us/Social-Services/Rat-Sightings/3q43-55fe>
- NYC Department of Health and Mental Hygiene via NYC Open Data. *Rodent Inspection*,
  dataset p937-wjvj. <https://data.cityofnewyork.us/d/p937-wjvj>. Counts downloaded
  with `scripts/download_inspections.py`; single inspections with their tax lot (S3)
  with `scripts/download_inspection_lots.py`.
- NYC Department of City Planning via NYC Open Data. *Primary Land Use Tax Lot Output
  (PLUTO)*, dataset 64uk-42ks, version 26v3. <https://data.cityofnewyork.us/d/64uk-42ks>
- U.S. Census Bureau via NYC Department of City Planning: 2010 Census table PL-P5,
  <https://www.nyc.gov/assets/planning/download/pdf/data-maps/nyc-population/census2010/t_pl_p5_nyc.pdf> and
  2020 Census redistricting data,
  <https://www.nyc.gov/assets/districting/downloads/pdf/dcp-presentation-5-11-22.pdf>
- NYC DOHMH via NYC Open Data. *Modified Zip Code Tabulation Areas (MODZCTA)*, dataset
  pri4-ifjk, column `pop_est` (2014–2018 ACS 5-year estimates).
  <https://data.cityofnewyork.us/d/pri4-ifjk>
- Methods: Sen, P. K. (1968). Estimates of the regression coefficient based on
  Kendall's tau. *JASA* 63(324). Mann, H. B. (1945). Nonparametric tests against
  trend. *Econometrica* 13(3). Implemented with `scipy.stats.theilslopes` and
  `scipy.stats.kendalltau`.
- Generative AI: parts of the code and documentation were drafted with help from
  Claude (Anthropic). Codex (OpenAI) helped revise the notebook and README
  and run project checks. The author reviewed the analysis and checked the results.
