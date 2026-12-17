# Response to peer review

Changes made after the peer review of December 2026. All results come from
`python -m ratsight.run --config config.yaml` on the full 311 snapshot.

| Review point | Change | Effect on results |
|---|---|---|
| **H1:** the population interpolation and the 2020 carry-forward are not explained; compare 2010, 2020 and interpolated populations | Documented in `load.population_by_year` and the README ("Assumptions and choices"). New table `h1_population_sensitivity` ranks the boroughs under each of the three population choices. | None. Manhattan > Brooklyn > Bronx > Staten Island > Queens under all three. |
| **H3:** raw ZIP counts ignore population; the conclusion should be about reports, not rats | New per-resident Gini (`metrics.weighted_gini`, population-weighted Lorenz curve) across 177 NYC DOHMH MODZCTA areas with 2014–18 ACS populations (`data/population_modzcta.csv`), with bootstrap intervals (table `h3_per_capita`, second line in the H3 figure). Hypothesis and conclusions now say "complaint reports". | Same direction. Per-resident Gini rose from 0.364 (2010) to 0.399 (2022); slope 95% CI 0.0000 to 0.0044, so the rise is borderline, but there is no sign of spreading. Verdict stays "not supported". |
| **H4:** `similar_ratio = 0.5` is an arbitrary decision rule | Removed from `config.yaml`. The verdict is now about direction only: "supported in direction" if both series rise (95% slope interval above zero). The difference in growth (complaints minus inspection share, % a year) is estimated directly with a paired-year bootstrap (`stats.growth_difference_ci`, table `h4_growth_difference`), rather than judged by whether two separate intervals overlap. `similar_ratio` can still be passed to reproduce the old rule. | Verdict: "supported in direction". Inspection share +2.2%/yr (95% CI 0.6 to 3.8), so inspections also rose; complaints +6.5%/yr. Difference +4.2 points a year (95% CI 1.1 to 10.6): complaints rose significantly faster. Equal pace is not claimed, since that would need an equivalence test. |
| **H4:** inspections are not a random sample | Stated in the README, the notebook, the critique (B7) and the `h4_inspections` docstring. The share is used only to compare trends over time. | Wording only. |
| **Reproducibility:** include the inspection summary and a small sample | `data/Rodent_Inspection_summary.csv` (1.2 MB) is now part of the repository; `scripts/download_inspections.py` writes there by default. New `data/sample/Rat_Sightings_sample.csv` (5% sample, 1.8 MB, `scripts/make_sample.py`) and `config_sample.yaml` run all six experiments without the 95 MB file. | None. |
| **Code (second reviewer):** `per_capita_rates()` used an inner join, so complaints for a borough-year with no population would be dropped without warning | Now a left join with `validate="many_to_one"`; any count row without a population raises a `ValueError` that lists the borough-years and the number of complaints affected. Duplicate population rows also raise an error. | None: every borough-year in 2010–2022 has a population, so no rows were being dropped. The check guards against future data (e.g. newer 311 files). |
| **Wording:** complaints and inspections are not direct measures of rats | New README section "What the results can and cannot show"; conclusions in the README and notebook reworded. | Wording only. |

Tests: 19 new tests in `tests/test_revisions.py` and `stats.py` doctests plus 2 tests and a doctest for `per_capita_rates` (85 in total, all passing).

## Follow-up question: did the mix of inspected sites change in 2020?

The notebook said the jump in H4 after 2019 may come from inspecting more urgent sites, but
did not test it. New supplementary check S3 downloads the inspections with their tax lot and
checks whether rats had been found at the same lot in the two years before.

- **2020.** Lots with a recent rat record made up 22% of initial inspections in 2019 and 29% in 2020.
  The number of inspections at those lots fell from about 38,700 to 16,400. The change in
  the mix accounts for 2.7 of the 7.5-point rise over the pooled 2015–2019 baseline (36%).
- **2021 and 2022: a small part.** It accounts for 2.5 of 16.4 points and 1.7 of 10.9 (15% each).
- **The rest** is rats found more often both at lots with a record and at other lots. That may
  be more rats, or other changes in which sites were inspected that S3 does not measure.
- **Effect on H4.** The verdict is unchanged, but 2.3 of the 2.6-point rise from 2012–13 to 2019
  goes with a larger share of visits to lots with a recent rat record, so the evidence from inspections is
  weaker than it looks. More rats also lead to more lots with a record, so this is not proof
  that the rise is only about where inspectors went.

The inspection records do not give the type of site, and S3 does not cover it. The 2020 result
is similar with a one-year or three-year look-back (2.0 and 3.2 points) and with 2019 alone as
the base year (2.1 of 7.0 points).
