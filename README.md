# Are rat sightings getting worse in NYC?

**IS597PR Final Project · Type I: critique and improvement of a published analysis**

Author: Youlin Wei

I went back to the NYC 311 data used in *New York City Rats Health Problem* to see what changes when I fix the original calculations. The [report notebook](notebooks/report.ipynb) walks through the four hypotheses below using the same snapshot of 220,517 complaints from January 2010 through June 2023, plus the Health Department's rodent inspection results for the same period. The annual trend and ZIP-code comparisons use the complete years, 2010–2022.

## Hypotheses and results

Each hypothesis tests one part of the original analysis. The IDs match the code, `config.yaml` and the files in `outputs/`.

| | Original claim | Hypothesis | Result |
|---|---|---|---|
| **H1** | Brooklyn has the most complaints per capita | Fixing the per-capita calculation changes the borough ranking | **Supported.** The original divided the Bronx's complaint total by Manhattan's population and mixed 2010 and 2020 census figures. Corrected, Manhattan comes first, ahead of Brooklyn. |
| **H2** | The problem is "getting worse year after year" | Complaints per 100,000 residents trend upward from 2010 to 2022, even after grouping repeat reports | **Supported.** The rate rose by about 13.7 per 100,000 residents a year (95% CI 7.0 to 17.3), and by 9.5 a year after grouping repeat reports (about 19% of reports). The rise was not steady: it went up in 8 of 12 year-to-year comparisons and fell from 2017 to 2020. |
| **H3** | Rats have "spread" and complaints are "more homogeneous" | Complaints became more evenly spread across ZIP codes (the Gini coefficient falls) | **Not supported.** The Gini rose slightly, from 0.550 in 2010 to 0.571 in 2022, so complaints became a little more concentrated. The original's "2016" heat map shows the 2010 complaints twice (20,918 points in two identical layers), so its maps could not show a change between those years. |
| **H4** | Inspection results back up the complaints (pass/fail by borough, inspections next to complaints) | The share of inspections finding rat activity rises along with the complaint rate | **Partly supported.** From 2010 to 2019, the share of initial inspections finding rat activity rose from 11.0% to 12.8%, about 2.2% a year in relative terms, while the complaint rate rose about 6.5% a year. The share jumped in 2020–2022, when the number of inspections dropped sharply. The original counted baiting and clean-up visits as failed inspections (40% "failed"); counting only real inspections, rat activity was found in 17%. |

Overall, complaints did rise, but the evidence that rats became more common is weaker than the original suggests, and the "spread" claim does not hold up.

Two smaller errors are checked as supplementary experiments and described in the [critique](docs/critique.md): the monthly averages (S1, the peak moves from June to July once corrected) and the effect of repeat complaints at the same address (S2).

These results describe how often people reported rat sightings through 311. Changes in reporting habits, app use, and neighborhood populations can all affect those counts.

## Run the notebook

From this project folder, install the package and the notebook dependencies:

```bash
python -m pip install -e ".[dev]"
```

Put the original `Rat_Sightings.csv` in `data/raw/` and download the inspection counts, as described in the [data instructions](data/README.md):

```bash
python scripts/download_inspections.py
```

Then open the notebook and choose **Kernel → Restart & Run All**.

```bash
jupyter lab notebooks/report.ipynb
```

The notebook reads [config.yaml](config.yaml) and calls the analysis functions in `src/ratsight/`. To run the full set of configured experiments, including the supplementary checks S1 and S2, use the command-line runner. It writes results to `outputs/`.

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
