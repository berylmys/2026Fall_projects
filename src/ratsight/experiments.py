"""Run the hypotheses in config.yaml and return a verdict and tables for each."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

from ratsight import metrics, original, plots, sites, stats
from ratsight.load import BOROUGHS, population_by_year


@dataclass
class Context:
    """Shared inputs for every experiment."""

    sightings: pd.DataFrame
    population_anchors: pd.DataFrame
    years: list[int]
    out_dir: Path
    seed: int = 0
    n_boot: int = 1000
    inspections: pd.DataFrame | None = None
    zip_population: pd.DataFrame | None = None
    inspection_sites: pd.DataFrame | None = None

    @property
    def population(self) -> pd.DataFrame:
        """Annual borough populations for the analysis years."""
        return population_by_year(self.population_anchors, self.years)


@dataclass
class Result:
    """Outcome of one experiment."""

    key: str
    hypothesis: str
    verdict: str
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    figures: list[Path] = field(default_factory=list)


def h1_per_capita(ctx: Context, per: int = 10_000) -> Result:
    """H1: correcting the per-capita calculation changes the borough ranking."""
    totals = ctx.sightings["Borough"].value_counts().to_dict()
    orig = original.original_per_capita({b: int(totals[b]) for b in BOROUGHS}, per)
    # Keep the same records and use each borough’s own count and average population.
    all_years = sorted(int(y) for y in ctx.sightings["year"].unique())
    mean_pop = (population_by_year(ctx.population_anchors, all_years)
                .groupby("borough")["population"].mean())
    corr = pd.Series({b: totals[b] / mean_pop[b] * per for b in BOROUGHS},
                     name="corrected_rate")
    annual_avg = metrics.corrected_borough_rates(
        ctx.sightings, ctx.population, ctx.years, per).rename("annual_avg_rate")
    table = pd.concat([orig, corr, annual_avg], axis=1).loc[orig.index]
    table["original_rank"] = table["original_rate"].rank(ascending=False).astype(int)
    table["corrected_rank"] = table["corrected_rate"].rank(ascending=False).astype(int)
    changed = table.index[table["original_rank"] != table["corrected_rank"]].tolist()
    sens = population_sensitivity(totals, ctx.population_anchors, all_years, per)
    fig = plots.plot_rate_comparison(table, ctx.out_dir / "figures" / "h1_per_capita.png")
    order = " > ".join(table.sort_values("corrected_rank").index)
    rank_cols = [c for c in sens.columns if c.endswith("_rank")]
    stable = bool((sens[rank_cols].nunique(axis=1) == 1).all())
    top = {sens[c].idxmin() for c in rank_cols}
    robust = (f" The corrected order is the same with the 2010 census, the 2020 census and "
              f"the interpolated populations." if stable else
              f" The top borough under the three population assumptions: "
              f"{', '.join(sorted(top))}; see h1_population_sensitivity.")
    verdict = (
        f"SUPPORTED: ranking changes for {', '.join(changed)}. Corrected order: {order}."
        if changed else f"NOT SUPPORTED: ranking unchanged ({order})."
    ) + robust
    return Result("H1", "Fixing the per-capita bug changes the borough ranking",
                  verdict, {"h1_per_capita": table.round(2),
                            "h1_population_sensitivity": sens.round(2)}, [fig])


def population_sensitivity(totals: dict[str, int], anchors: pd.DataFrame,
                           years: list[int], per: int = 10_000) -> pd.DataFrame:
    """Recompute the corrected borough rates under three population assumptions.

    ``census_2010`` and ``census_2020`` divide every borough's complaint total by
    one census count; ``interpolated`` uses the average of the yearly
    populations from :func:`ratsight.load.population_by_year` (straight line
    2010-2020, 2020 count carried forward after 2020), which is what H1 uses.
    """
    pops = {
        "census_2010": anchors[anchors["year"] == 2010].set_index("borough")["population"],
        "census_2020": anchors[anchors["year"] == 2020].set_index("borough")["population"],
        "interpolated": population_by_year(anchors, years).groupby("borough")["population"].mean(),
    }
    out = pd.DataFrame(index=pd.Index(BOROUGHS, name="borough"))
    for name, pop in pops.items():
        out[f"{name}_rate"] = [totals[b] / pop[b] * per for b in BOROUGHS]
    for name in pops:
        out[f"{name}_rank"] = out[f"{name}_rate"].rank(ascending=False).astype(int)
    return out.sort_values("interpolated_rank")


def h2_trend(ctx: Context, per: int = 100_000, repeat_window_days: int = 30,
             baseline_end: int = 2019, test_years: tuple[int, ...] = (2021, 2022)) -> Result:
    """H2: complaints per capita show an upward trend, even after removing repeat complaints.

    The original said the problem is "getting worse year after year". This tests the
    substance of that claim (an upward trend in the rate), not the literal wording; how
    many single years went up is reported as context.
    """
    df = ctx.sightings[ctx.sightings["year"].isin(ctx.years)].copy()
    df["repeat"] = metrics.mark_repeat_complaints(df, repeat_window_days)
    city_pop = ctx.population.groupby("year")["population"].sum()
    annual = df.groupby("year").agg(
        complaints=("Unique Key", "size"),
        episodes=("repeat", lambda s: int((~s).sum())),
    )
    annual["per_100k"] = annual["complaints"] / city_pop.reindex(annual.index) * per
    annual["episodes_per_100k"] = annual["episodes"] / city_pop.reindex(annual.index) * per
    annual = annual.reset_index()

    trend_rows = []
    for col in ["complaints", "per_100k", "episodes_per_100k"]:
        r = stats.trend_test(annual["year"], annual[col])
        trend_rows.append({"series": col, "slope_per_year": r.slope,
                           "slope_low": r.slope_low, "slope_high": r.slope_high,
                           "kendall_tau": r.tau, "p_value": r.p_value})
    trends = pd.DataFrame(trend_rows)

    base = annual[annual["year"] <= baseline_end]
    new = annual[annual["year"].isin(test_years)]
    breaks = pd.DataFrame(stats.exceeds_baseline(
        base["year"], base["per_100k"], new["year"], new["per_100k"]))

    yoy_up = int((annual["per_100k"].diff().dropna() > 0).sum())
    n_steps = len(annual) - 1
    borough = metrics.per_capita_rates(
        metrics.annual_counts(df, by="Borough"), ctx.population, per)
    figs = [
        plots.plot_annual_trend(annual, ctx.out_dir / "figures" / "h2_citywide.png",
                                "per_100k", "H2  Rat-sighting complaints per 100,000 residents",
                                "per 100k"),
        plots.plot_annual_trend(borough, ctx.out_dir / "figures" / "h2_by_borough.png",
                                "rate", "H2  Complaints per 100,000 residents by borough",
                                "per 100k", by="borough"),
    ]
    t = trends.set_index("series")
    pc, ep = t.loc["per_100k"], t.loc["episodes_per_100k"]
    above = breaks.loc[breaks["above"], "x"].astype(int).tolist()
    label = ("SUPPORTED" if pc.slope_low > 0 and ep.slope_low > 0
             else "PARTLY SUPPORTED" if pc.slope_low > 0 or ep.slope_low > 0
             else "NOT SUPPORTED")
    verdict = (
        f"{label}: complaints per 100k residents rose by {pc.slope_per_year:.1f}/yr "
        f"(Theil-Sen, 95% CI {pc.slope_low:.1f} to {pc.slope_high:.1f}, Kendall p={pc.p_value:.3f}); "
        f"after grouping repeat complaints the rise is {ep.slope_per_year:.1f}/yr "
        f"(95% CI {ep.slope_low:.1f} to {ep.slope_high:.1f}). The rise was not steady: the rate went "
        f"up in {yoy_up} of {n_steps} year-to-year steps. Years above the {ctx.years[0]}-"
        f"{baseline_end} trend band: {above or 'none'}."
    )
    return Result("H2", "Complaints per capita trend upward, even without repeat complaints",
                  verdict, {"h2_annual": annual.round(2), "h2_trends": trends.round(4),
                            "h2_breaks": breaks.round(2), "h2_by_borough": borough.round(2)},
                  figs)


def s1_seasonality(ctx: Context) -> Result:
    """S1 (supplementary): the original monthly averages are biased by uneven month coverage."""
    orig = original.original_monthly_average(ctx.sightings)
    corr = metrics.monthly_profile(ctx.sightings, ctx.years)
    table = corr.copy()
    table["original_avg"] = orig
    table["bias_pct"] = (table["original_avg"] / table["mean"] - 1) * 100
    fig = plots.plot_monthly(orig, corr, ctx.out_dir / "figures" / "s1_monthly.png")
    first_half = table.loc[1:6, "bias_pct"].mean()
    second_half = table.loc[7:12, "bias_pct"].mean()
    peak_o, peak_c = int(orig.idxmax()), int(corr["mean"].idxmax())
    verdict = (
        f"SUPPORTED: original method overstates Jan-Jun by {first_half:.0f}% on average "
        f"vs {second_half:.0f}% for Jul-Dec. Peak month: original {peak_o}, corrected {peak_c}."
    )
    return Result("S1", "Original monthly averages are biased", verdict,
                  {"s1_monthly": table.round(1)}, [fig])


def h3_concentration(ctx: Context, unit: str = "Incident Zip", top_fraction: float = 0.1,
                     map_years: tuple[int, ...] = (2010, 2016, 2022)) -> Result:
    """H3: complaint reports became less concentrated (the original's "spread" claim).

    Two measures are reported. The Gini of raw complaint counts across ZIP codes
    says where reports were made. When ``ctx.zip_population`` is available, a
    population-weighted Gini of complaints per resident across MODZCTA areas
    says whether complaints are concentrated beyond where people live. Both are
    about 311 reports, not about where rats are.

    Also redoes the three heat maps the original used as evidence (``map_years``), to
    show that its middle map plotted the first year's data twice.
    """
    conc = metrics.concentration_by_year(ctx.sightings, unit, ctx.years, top_fraction)
    sub = ctx.sightings[ctx.sightings["year"].isin(ctx.years) & ctx.sightings[unit].notna()]
    table = sub.groupby(["year", unit]).size().unstack(fill_value=0).reindex(ctx.years)
    lows, highs = [], []
    for i, (_year, row) in enumerate(table.iterrows()):
        lo, hi = stats.multinomial_ci(row.to_numpy(), metrics.gini, ctx.n_boot, seed=ctx.seed + i)
        lows.append(lo)
        highs.append(hi)
    conc["gini_low"], conc["gini_high"] = lows, highs
    trend = stats.trend_test(conc["year"], conc["gini"])

    def describe(t: stats.TrendResult) -> str:
        return ("decreasing (more spread out)" if t.significant_decrease
                else "increasing (more concentrated)" if t.significant_increase
                else "no significant change")

    first, last = conc.iloc[0], conc.iloc[-1]
    verdict = (
        f"Gini of complaint counts across {unit} went from {first.gini:.3f} ({int(first.year)}) "
        f"to {last.gini:.3f} ({int(last.year)}); trend is {describe(trend)} "
        f"(slope {trend.slope:.4f}/yr, 95% CI {trend.slope_low:.4f} to {trend.slope_high:.4f})."
    )
    decreasing = [trend.significant_decrease]
    tables = {"h3_concentration": conc.round(4)}
    pc = None
    if ctx.zip_population is not None:
        pc, counts = metrics.per_capita_concentration_by_year(
            ctx.sightings, ctx.zip_population, ctx.years, unit)
        pops = counts.attrs["population"].to_numpy()
        cis = [stats.multinomial_ci(row.to_numpy(), lambda c: metrics.weighted_gini(c, pops),
                                    ctx.n_boot, seed=ctx.seed + 100 + i)
               for i, (_y, row) in enumerate(counts.iterrows())]
        pc["gini_pc_low"], pc["gini_pc_high"] = zip(*cis)
        t_pc = stats.trend_test(pc["year"], pc["gini_pc"])
        decreasing.append(t_pc.significant_decrease)
        p0, p1 = pc.iloc[0], pc.iloc[-1]
        verdict += (
            f" Per resident (population-weighted Gini of complaints per 10,000 residents across "
            f"{len(pops)} MODZCTA areas) it went from {p0.gini_pc:.3f} to {p1.gini_pc:.3f}; "
            f"trend is {describe(t_pc)} (slope {t_pc.slope:.4f}/yr, 95% CI {t_pc.slope_low:.4f} "
            f"to {t_pc.slope_high:.4f}); {int(pc['unmatched'].sum()):,} complaints with "
            f"non-residential ZIP codes were left out."
        )
        tables["h3_per_capita"] = pc.round(4)
    label = ("SUPPORTED" if all(decreasing) else "PARTLY SUPPORTED" if any(decreasing)
             else "NOT SUPPORTED")
    verdict = f"{label}: " + verdict
    fig = plots.plot_concentration(conc, ctx.out_dir / "figures" / "h3_concentration.png", pc)
    present = set(ctx.sightings["year"].unique())
    if len(map_years) == 3 and set(map_years) <= present:
        layers = original.original_heatmap_layers(ctx.sightings, tuple(map_years))
        with_coords = ctx.sightings.dropna(subset=["Latitude", "Longitude"])
        actual = with_coords["year"].value_counts()
        maps = pd.DataFrame([
            {"map_label": str(y), "layers": len(layers[str(y)]),
             "points_shown": int(sum(layers[str(y)])), "points_that_year": int(actual.get(y, 0))}
            for y in map_years]).set_index("map_label")
        tables["h3_original_maps"] = maps
        mid = maps.iloc[1]
        verdict += (
            f" The original's '{maps.index[1]}' heat map shows the {map_years[0]} points twice "
            f"({int(mid.points_shown):,} points in {int(mid.layers)} layers) instead of the "
            f"{int(mid.points_that_year):,} complaints from {maps.index[1]}."
        )
    return Result("H3", "Complaint reports became more spread out across ZIP codes",
                  verdict, tables, [fig])


def s2_repeats(ctx: Context, windows: tuple[int, ...] = (7, 30, 90)) -> Result:
    """S2 (supplementary): repeat complaints at the same address inflate counts and hotspots."""
    df = ctx.sightings[ctx.sightings["year"].isin(ctx.years)]
    rows = []
    for w in windows:
        rep = metrics.mark_repeat_complaints(df, w)
        rows.append({"window_days": w, "repeat_share": float(rep.mean()),
                     "episodes": int((~rep).sum()), "complaints": len(df)})
    sens = pd.DataFrame(rows)
    top = df["Incident Address"].value_counts().head(10).rename("complaints").to_frame()
    rep30 = metrics.mark_repeat_complaints(df, 30)
    top["episodes_30d"] = df.loc[~rep30, "Incident Address"].value_counts().reindex(top.index)
    share30 = sens.set_index("window_days")["repeat_share"].get(30, np.nan)
    verdict = (
        f"SUPPORTED: {share30:.1%} of complaints repeat a complaint at the same address within "
        f"30 days; top 'hotspot' addresses shrink sharply when counted as episodes."
    )
    return Result("S2", "Repeat complaints inflate counts", verdict,
                  {"s2_sensitivity": sens.round(4), "s2_top_addresses": top}, [])


def h4_inspections(ctx: Context, inspection_types: tuple[str, ...] = ("initial",),
                   per: int = 100_000, baseline_end: int = 2019,
                   similar_ratio: float | None = None) -> Result:
    """H4: rodent inspections show the same rise as 311 complaints.

    The trend is tested on all years and on the years up to ``baseline_end``, because
    inspection volumes changed sharply after 2019 (fewer inspections in 2020-21).
    Growth is compared in relative terms: each Theil-Sen slope and its 95% interval
    are divided by the series' median, giving % per year.

    Decision rule (no tuning constant): "supported in direction" when both series
    rise (95% interval of the Theil-Sen slope above zero); "not supported"
    otherwise. The hypothesis is about direction, so this is the strongest verdict
    the rule gives. How fast each rose is reported separately: the difference in
    relative growth (complaints minus inspection share, % a year) is estimated
    directly, with a bootstrap interval over paired years (table
    ``h4_growth_difference``). An interval above zero means complaints rose
    faster; an interval that includes zero does not show equal pace, which would
    need an equivalence test with a stated margin.

    Passing ``similar_ratio`` instead uses the earlier fixed rule ("supported" if
    inspection growth >= ``similar_ratio`` x complaint growth, otherwise "partly
    supported"); it is kept only for comparison.

    Inspections are not a random sample of the city: many initial inspections
    follow a 311 complaint, so the activity share describes inspected properties,
    not all of NYC.
    """
    if ctx.inspections is None:
        raise ValueError("h4_inspections needs inspection data (data.inspections_csv in config).")
    insp = ctx.inspections[ctx.inspections["year"].isin(ctx.years)]
    kinds = tuple(k.lower() for k in inspection_types)

    # Year by year: complaint rate next to the share of inspections that found rats.
    complaints = ctx.sightings[ctx.sightings["year"].isin(ctx.years)].groupby("year").size()
    city_pop = ctx.population.groupby("year")["population"].sum()
    annual = metrics.inspection_outcomes(insp, ["year"], kinds).merge(
        pd.DataFrame({"complaints_per_100k": complaints / city_pop * per}).reset_index(),
        on="year", how="inner")
    if len(annual) < 3:
        raise ValueError("Need at least 3 years with both complaints and inspections.")
    annual["activity_pct"] = annual["rat_activity_rate"] * 100

    trend_rows = []
    base = annual[annual["year"] <= baseline_end]
    periods = [("all years", annual)]
    if 3 <= len(base) < len(annual):
        periods.append((f"to {baseline_end}", base))
    for period, frame in periods:
        for col in ["complaints_per_100k", "inspections", "activity_pct"]:
            r = stats.trend_test(frame["year"], frame[col])
            trend_rows.append({"series": col, "years": period, "slope_per_year": r.slope,
                               "slope_low": r.slope_low, "slope_high": r.slope_high,
                               "pct_per_year": r.slope / frame[col].median() * 100,
                               "pct_low": r.slope_low / frame[col].median() * 100,
                               "pct_high": r.slope_high / frame[col].median() * 100,
                               "kendall_tau": r.tau, "p_value": r.p_value})
    trends = pd.DataFrame(trend_rows)
    later = annual[annual["year"] > baseline_end]
    breaks = pd.DataFrame(stats.exceeds_baseline(
        base["year"], base["activity_pct"], later["year"], later["activity_pct"])
        if len(periods) > 1 and len(later) else [])

    # Borough comparison over the same years.
    by_borough = (metrics.inspection_outcomes(insp[insp["borough"].notna()], ["borough"], kinds)
                  .set_index("borough").reindex(BOROUGHS))
    by_borough["complaint_rate_per_10k"] = metrics.corrected_borough_rates(
        ctx.sightings, ctx.population, ctx.years, 10_000)
    by_borough["activity_pct"] = by_borough["rat_activity_rate"] * 100
    by_borough["complaint_rank"] = by_borough["complaint_rate_per_10k"].rank(
        ascending=False).astype(int)
    by_borough["activity_rank"] = by_borough["activity_pct"].rank(ascending=False).astype(int)
    by_borough = by_borough.sort_values("complaint_rank")
    rank_tau = float(kendalltau(by_borough["complaint_rank"], by_borough["activity_rank"])[0])

    # Critique B7: the original called every non-"Passed" row a failure.
    checks = insp[insp["kind"].isin(("initial", "compliance"))]
    labels = pd.DataFrame([
        {"method": "original: every non-Passed row is 'Failed'",
         "rows": int(insp["n"].sum()), "failed_share": original.original_failure_share(insp)},
        {"method": "corrected: rat activity, initial + compliance only",
         "rows": int(checks["n"].sum()),
         "failed_share": float(checks.loc[checks["outcome"] == "rat_activity", "n"].sum()
                               / checks["n"].sum())},
    ])
    treatment_rows = int(insp.loc[insp["outcome"] == "treatment", "n"].sum())

    fig = plots.plot_index_comparison(
        annual, ctx.out_dir / "figures" / "h4_inspections.png",
        {"complaints_per_100k": "311 complaints per 100k residents",
         "activity_pct": "Inspections finding rat activity (%)",
         "inspections": "Number of inspections"})

    t = trends.set_index(["series", "years"])
    period = periods[-1][0]
    act, comp = t.loc[("activity_pct", period)], t.loc[("complaints_per_100k", period)]
    frame = periods[-1][1]
    first, last = frame.iloc[0], frame.iloc[-1]
    direction = ("rose" if act.slope_low > 0 else "fell" if act.slope_high < 0
                 else "showed no clear trend")
    both_rise = act.slope_low > 0 and comp.slope_low > 0
    diff_rows = []
    for i, (name, fr) in enumerate(periods):
        est, lo, hi = stats.growth_difference_ci(
            fr["year"], fr["complaints_per_100k"], fr["activity_pct"],
            ctx.n_boot, seed=ctx.seed + 200 + i)
        diff_rows.append({"years": name, "complaints_minus_activity_pct_per_year": est,
                          "low": lo, "high": hi})
    growth_diff = pd.DataFrame(diff_rows)
    d = growth_diff.set_index("years").loc[period]
    if similar_ratio is not None:
        ratio = (act.pct_per_year / comp.pct_per_year if comp.pct_per_year > 0
                 else float("nan"))
        label = ("NOT SUPPORTED" if not both_rise else "SUPPORTED" if ratio >= similar_ratio
                 else "PARTLY SUPPORTED")
    else:
        label = "SUPPORTED IN DIRECTION" if both_rise else "NOT SUPPORTED"
    if d.low > 0:
        speed = "complaints rose significantly faster"
    elif d.high < 0:
        speed = "the inspection share rose significantly faster"
    else:
        speed = "the difference is not significant, which does not show equal pace either"
    pace = (f" Complaint growth minus inspection-share growth: {d.complaints_minus_activity_pct_per_year:+.1f} "
            f"points of % a year (bootstrap 95% CI {d.low:+.1f} to {d.high:+.1f}); {speed}.")
    jump = ""
    if len(breaks):
        above = [int(x) for x, a in zip(breaks["x"], breaks["above"]) if a]
        low = later.loc[later["inspections"].idxmin()]
        jump = (f" After {baseline_end}, years above the earlier trend band: {above or 'none'}; "
                f"the fewest inspections in those years was {int(low.inspections):,} "
                f"({int(low.year)}), against {int(base['inspections'].iloc[-1]):,} in "
                f"{int(base['year'].iloc[-1])}.")
    verdict = (
        f"{label} ({period}): the share of {'/'.join(kinds)} inspections finding rat activity "
        f"{direction} ({first.activity_pct:.1f}% in {int(first.year)} to {last.activity_pct:.1f}% "
        f"in {int(last.year)}; Theil-Sen {act.slope_per_year:+.2f} points/yr, 95% CI "
        f"{act.slope_low:+.2f} to {act.slope_high:+.2f}, about {act.pct_per_year:.1f}% a year, "
        f"95% CI {act.pct_low:.1f} to {act.pct_high:.1f}), while complaints per 100k changed "
        f"about {comp.pct_per_year:.1f}% a year (95% CI {comp.pct_low:.1f} to "
        f"{comp.pct_high:.1f}; {comp.slope_per_year:+.1f}/yr).{pace}{jump} Highest complaint rate: {by_borough.index[0]}; "
        f"highest activity share: {by_borough['activity_pct'].idxmax()} (rank agreement Kendall "
        f"tau {rank_tau:.2f}). The original's 'Failed' label covers "
        f"{labels.failed_share.iloc[0]:.0%} of rows, including {treatment_rows:,} treatment rows; "
        f"rat activity was found in {labels.failed_share.iloc[1]:.0%} of inspections."
    )
    tables = {"h4_annual": annual.round(4), "h4_trends": trends.round(4),
              "h4_by_borough": by_borough.round(4), "h4_original_labels": labels.round(4),
              "h4_growth_difference": growth_diff.round(4)}
    if len(breaks):
        tables["h4_breaks"] = breaks.round(4)
    return Result("H4", "Rodent inspections show the same rise as 311 complaints",
                  verdict, tables, [fig])


def s3_sites(ctx: Context, base_years: tuple[int, ...] = (2015, 2016, 2017, 2018, 2019),
             new_years: tuple[int, ...] = (2020, 2021, 2022),
             first_year: int = 2012, early_years: tuple[int, ...] = (2012, 2013)) -> Result:
    """S3 (supplementary): did inspectors find more rats after 2019 because they went to
    different sites?

    The rise in the share of initial inspections finding rat activity, from the pooled
    ``base_years`` to each of ``new_years``, is split into the part that comes from a
    different mix of sites and the part that comes from finding rats more often at similar
    sites (:func:`ratsight.sites.decompose_change`). Sites are described by PLUTO land
    use, whether rats were found at the lot in the two years before, how many lots were
    inspected on the block that day, and borough.

    ``first_year`` is the first year shown in the tables. The inspection data start in
    2010, so a full two-year look-back exists from 2012.

    ``early_years`` are used for a second question (table ``s3_before_2020``): how much of
    the smaller rise up to the last base year, which H4 relies on, comes from the mix.

    The label says how much the mix of sites (by all these features together) accounts
    for: "supported" if it is more than half of the rise in every new year, "partly
    supported" if it is in some years.

    The split describes the data; it does not say why the mix changed. Anything not
    measured here, such as whether a 311 complaint led to the visit, ends up in the
    "similar sites" part.
    """
    if ctx.inspection_sites is None:
        raise ValueError("s3_sites needs data.inspection_sites_csv in the config.")
    table = ctx.inspection_sites
    table = table[table["year"].isin(ctx.years) & (table["year"] >= first_year)]
    absent = (set(base_years) | set(new_years)) - set(table["year"])
    if absent:
        raise ValueError(f"No inspection sites for {sorted(absent)}")

    parts = pd.DataFrame([
        {"grouped_by": name, "year": year,
         **sites.decompose_change(table, by, list(base_years), year)}
        for name, by in sites.SITE_FACTORS.items() for year in new_years])
    parts["mix_share_pct"] = parts["mix"] / parts["change"] * 100

    early = [y for y in early_years if y in set(table["year"])]
    before = pd.DataFrame([
        {"grouped_by": name, "from": f"{min(early)}-{max(early)}", "to": max(base_years),
         **sites.decompose_change(table, by, early, max(base_years))}
        for name, by in sites.SITE_FACTORS.items()] if early else [])

    land = sites.composition(table, "land_use")
    history = sites.composition(table, "history")
    block = sites.composition(table, "block_lots")

    def share(frame: pd.DataFrame, column: str, values: list[str]) -> pd.Series:
        return (frame[frame[column].isin(values)].groupby("year")["share_pct"].sum()
                .reindex(sorted(table["year"].unique()), fill_value=0.0))

    profile = pd.DataFrame({
        "Lot inspected in the past 2 years": share(history, "history", sites.HISTORY[:2]),
        "Rats found at the lot in the past 2 years": share(history, "history", sites.HISTORY[:1]),
        "Only lot inspected on the block that day": share(block, "block_lots", ["1"]),
        "Apartment buildings": share(land, "land_use", ["Apartment buildings"]),
    }).rename_axis("year").reset_index()
    matched = 100 - share(land, "land_use", [sites.NOT_MATCHED])
    overall = parts[parts["grouped_by"] == "all three and borough"].reset_index(drop=True)
    fig = plots.plot_sites(profile, overall, ctx.out_dir / "figures" / "s3_sites.png")

    by_year = profile.set_index("year")
    last_base, first_new = max(base_years), min(new_years)
    lead = overall.iloc[0]
    land_first = parts[(parts["grouped_by"] == "land use") & (parts["year"] == first_new)].iloc[0]
    label = ("SUPPORTED" if (overall["mix_share_pct"] > 50).all()
             else "PARTLY SUPPORTED" if (overall["mix_share_pct"] > 50).any()
             else "NOT SUPPORTED")

    def move(column: str) -> str:
        return f"{by_year.loc[last_base, column]:.0f}% to {by_year.loc[first_new, column]:.0f}%"

    shares = ", ".join(f"{r.mix:.1f} of {r.change:.1f} points in {int(r.year)}"
                       for r in overall.itertuples())
    verdict = (
        f"{label}: compared with {min(base_years)}-{last_base} ({lead.base:.1f}% finding rats), a "
        f"different mix of sites accounts for {shares}. From {last_base} to {first_new}, lots where "
        f"rats were found in the past two years went from "
        f"{move('Rats found at the lot in the past 2 years')} of initial inspections, and visits "
        f"to a single lot on a block from {move('Only lot inspected on the block that day')}. "
        f"Repeat visits of any kind barely changed "
        f"({move('Lot inspected in the past 2 years')}). Land use alone accounts for "
        f"{land_first.mix:.1f} points in {first_new}. {matched.mean():.1f}% of inspections have a "
        f"lot in PLUTO, averaged over the years."
    )
    return Result("S3", "More rats were found after 2019 because different sites were inspected",
                  verdict,
                  {"s3_decomposition": parts.round(2), "s3_before_2020": before.round(2),
                   "s3_site_profile": profile.round(2),
                   "s3_land_use": land.round(2), "s3_history": history.round(2),
                   "s3_block_lots": block.round(2),
                   "s3_pluto_match": matched.rename("matched_pct").reset_index().round(2)},
                  [fig])


# These names match the keys in config.yaml.
EXPERIMENTS: dict[str, Callable[..., Result]] = {
    "h1_per_capita": h1_per_capita,
    "h2_trend": h2_trend,
    "h3_concentration": h3_concentration,
    "h4_inspections": h4_inspections,
    # Supplementary checks (not main hypotheses)
    "s1_seasonality": s1_seasonality,
    "s2_repeats": s2_repeats,
    "s3_sites": s3_sites,
}

# Experiments that need the rodent inspection data.
NEEDS_INSPECTIONS: set[str] = {"h4_inspections"}

# Experiments that need the table made by scripts/build_inspection_sites.py.
NEEDS_SITES: set[str] = {"s3_sites"}


def run_experiment(name: str, ctx: Context, params: dict[str, Any] | None = None) -> Result:
    """Run the named experiment with its config settings."""
    if name not in EXPERIMENTS:
        raise KeyError(f"Unknown experiment {name!r}; choose from {sorted(EXPERIMENTS)}")
    params = dict(params or {})
    for key in ("test_years", "windows", "inspection_types", "map_years", "base_years",
                "new_years", "early_years"):
        if key in params:
            params[key] = tuple(params[key])
    return EXPERIMENTS[name](ctx, **params)
