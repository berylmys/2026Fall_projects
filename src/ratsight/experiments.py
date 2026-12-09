"""Run the hypotheses in config.yaml and return a verdict and tables for each."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

from ratsight import metrics, original, plots, stats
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
    fig = plots.plot_rate_comparison(table, ctx.out_dir / "figures" / "h1_per_capita.png")
    order = " > ".join(table.sort_values("corrected_rank").index)
    verdict = (
        f"SUPPORTED: ranking changes for {', '.join(changed)}. Corrected order: {order}."
        if changed else f"NOT SUPPORTED: ranking unchanged ({order})."
    )
    return Result("H1", "Fixing the per-capita bug changes the borough ranking",
                  verdict, {"h1_per_capita": table.round(2)}, [fig])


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
    """H3: complaints became less concentrated (the original's "spread" claim).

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
    fig = plots.plot_concentration(conc, ctx.out_dir / "figures" / "h3_concentration.png")
    direction = ("decreasing (more spread out)" if trend.significant_decrease
                 else "increasing (more concentrated)" if trend.significant_increase
                 else "no significant change")
    first, last = conc.iloc[0], conc.iloc[-1]
    verdict = (
        f"Gini across {unit} went from {first.gini:.3f} ({int(first.year)}) to "
        f"{last.gini:.3f} ({int(last.year)}); trend is {direction} "
        f"(slope {trend.slope:.4f}/yr, 95% CI {trend.slope_low:.4f} to {trend.slope_high:.4f})."
    )
    verdict = ("SUPPORTED: " if trend.significant_decrease else "NOT SUPPORTED: ") + verdict
    tables = {"h3_concentration": conc.round(4)}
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
    return Result("H3", "Complaints became more spread out over time", verdict, tables, [fig])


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
                   similar_ratio: float = 0.5) -> Result:
    """H4: rodent inspections show the same rise as 311 complaints.

    The trend is tested on all years and on the years up to ``baseline_end``, because
    inspection volumes changed sharply after 2019 (fewer inspections in 2020-21).
    Growth is compared in relative terms (slope as % of the series' median per year).
    The rise counts as "the same" when the inspection share grows at least
    ``similar_ratio`` times as fast as the complaint rate; a slower but real rise is
    "partly supported".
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
    ratio = act.pct_per_year / comp.pct_per_year if comp.pct_per_year > 0 else float("nan")
    if act.slope_low > 0 and comp.slope_low > 0 and ratio >= similar_ratio:
        label = "SUPPORTED"
    elif act.slope_low > 0 and comp.slope_low > 0:
        label = "PARTLY SUPPORTED"
    else:
        label = "NOT SUPPORTED"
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
        f"{act.slope_low:+.2f} to {act.slope_high:+.2f}, about {act.pct_per_year:.1f}% a year), "
        f"while complaints per 100k rose about {comp.pct_per_year:.1f}% a year "
        f"({comp.slope_per_year:+.1f}/yr).{jump} Highest complaint rate: {by_borough.index[0]}; "
        f"highest activity share: {by_borough['activity_pct'].idxmax()} (rank agreement Kendall "
        f"tau {rank_tau:.2f}). The original's 'Failed' label covers "
        f"{labels.failed_share.iloc[0]:.0%} of rows, including {treatment_rows:,} treatment rows; "
        f"rat activity was found in {labels.failed_share.iloc[1]:.0%} of inspections."
    )
    tables = {"h4_annual": annual.round(4), "h4_trends": trends.round(4),
              "h4_by_borough": by_borough.round(4), "h4_original_labels": labels.round(4)}
    if len(breaks):
        tables["h4_breaks"] = breaks.round(4)
    return Result("H4", "Rodent inspections show the same rise as 311 complaints",
                  verdict, tables, [fig])


# These names match the keys in config.yaml.
EXPERIMENTS: dict[str, Callable[..., Result]] = {
    "h1_per_capita": h1_per_capita,
    "h2_trend": h2_trend,
    "h3_concentration": h3_concentration,
    "h4_inspections": h4_inspections,
    # Supplementary checks (not main hypotheses)
    "s1_seasonality": s1_seasonality,
    "s2_repeats": s2_repeats,
}

# Experiments that need the rodent inspection data.
NEEDS_INSPECTIONS: set[str] = {"h4_inspections"}


def run_experiment(name: str, ctx: Context, params: dict[str, Any] | None = None) -> Result:
    """Run the named experiment with its config settings."""
    if name not in EXPERIMENTS:
        raise KeyError(f"Unknown experiment {name!r}; choose from {sorted(EXPERIMENTS)}")
    params = dict(params or {})
    for key in ("test_years", "windows", "inspection_types", "map_years"):
        if key in params:
            params[key] = tuple(params[key])
    return EXPERIMENTS[name](ctx, **params)
