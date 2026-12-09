# Are rat sightings getting worse in NYC?

**IS597PR Final Project · Type I: critique and improvement of a published analysis**

Author: Youlin Wei

I went back to the NYC 311 data used in *New York City Rats Health Problem* to see what changes when I fix the original calculations. The [report notebook](notebooks/report.ipynb) walks through four questions using the same snapshot of 220,517 complaints from January 2010 through June 2023, plus the Health Department's rodent inspection results for the same period. The annual trend and ZIP-code comparisons use the complete years, 2010–2022.

## What I found

1. **Which borough comes out on top after correcting the rates?** Manhattan overtakes Brooklyn when each borough's total is divided by its own average population over the data period.
2. **Did complaints really rise every year?** The citywide complaint rate rose overall, with increases in 8 of 12 year-to-year comparisons. About 19% of reports in the full years were flagged as repeats using a 30-day window for the same address and ZIP code. The upward trend held after grouping those reports.
3. **Did complaints become more evenly spread across ZIP codes?** The Gini coefficient rose slightly, from 0.550 in 2010 to 0.571 in 2022, suggesting that reports became a little more concentrated.
4. **Do inspectors find more rats when complaints go up?** From 2010 to 2019, the share of initial inspections finding rat activity rose only slightly, from 11.0% to 12.8%, while the complaint rate rose much faster. The share jumped in 2020–2022, when the number of inspections dropped sharply. The original's pass/fail split counted baiting and clean-up visits as failed inspections (40% "failed"); counting only real inspections, rat activity was found in 17%.

The report follows the order above. Questions 1–4 use experiment IDs H1, H2, H4, and H6, respectively, in the code and output files.

These results describe how often people reported rat sightings through 311. Changes in reporting habits, app use, and neighborhood populations can all affect those counts.

## Run the notebook

From this project folder, install the package and the notebook dependencies:

```bash
python -m pip install -e ".[dev]"
```

Put the original `Rat_Sightings.csv` in `data/raw/` using the [data instructions](data/README.md). Then open the notebook and choose **Kernel → Restart & Run All**.

```bash
jupyter lab notebooks/report.ipynb
```

The notebook reads [config.yaml](config.yaml) and calls the analysis functions in `src/ratsight/`. To run the full set of configured experiments, including the monthly comparison and repeat-window checks, use the command-line runner. It writes results to `outputs/`.

```bash
python -m ratsight.run --config config.yaml
python -m pytest
```

The tests include a run of the report in a fresh kernel with a small sample dataset.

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
  with `scripts/download_inspections.py`.
- U.S. Census Bureau via NYC Department of City Planning: 2010 Census table PL-P5,
  <https://www.nyc.gov/assets/planning/download/pdf/data-maps/nyc-population/census2010/t_pl_p5_nyc.pdf> and
  2020 Census redistricting data,
  <https://www.nyc.gov/assets/districting/downloads/pdf/dcp-presentation-5-11-22.pdf>
- Methods: Sen, P. K. (1968). Estimates of the regression coefficient based on
  Kendall's tau. *JASA* 63(324). Mann, H. B. (1945). Nonparametric tests against
  trend. *Econometrica* 13(3). Implemented with `scipy.stats.theilslopes` and
  `scipy.stats.kendalltau`.
- Generative AI: parts of the code and documentation were drafted with help from
  Claude (Anthropic). Codex (OpenAI) helped revise the notebook and README
  and run project checks. The author reviewed the analysis and checked the results.
