"""Redo the original notebook’s calculations for comparison.

Source: https://github.com/federicodt/nyc-rat-health-problem
"""

from __future__ import annotations

import pandas as pd

# Cell 36 mixed population counts from 2010 and 2020.
ORIGINAL_POPULATION: dict[str, int] = {
    "Manhattan": 1694251,  # 2020 census
    "Bronx": 1472654,  # 2020 census
    "Brooklyn": 2736074,  # 2020 census
    "Staten Island": 468730,  # 2010 census
    "Queens": 2230722,  # 2010 census
}

# Cell 36 used Bronx counts for Manhattan and Queens counts for the Bronx.
ORIGINAL_NUMERATOR_SOURCE: dict[str, str] = {
    "Manhattan": "Bronx",
    "Bronx": "Queens",
    "Brooklyn": "Brooklyn",
    "Staten Island": "Staten Island",
    "Queens": "Queens",
}


def original_per_capita(totals: dict[str, int], per: int = 10_000) -> pd.Series:
    """Redo the original complaints-per-10,000 calculation from cell 36.

    >>> totals = {"Brooklyn": 79778, "Manhattan": 58366, "Bronx": 40563,
    ...           "Queens": 32878, "Staten Island": 8913}
    >>> original_per_capita(totals).round(2).to_dict()
    {'Brooklyn': 291.58, 'Manhattan': 239.42, 'Bronx': 223.26, 'Staten Island': 190.15, 'Queens': 147.39}
    """
    rates = {
        borough: totals[ORIGINAL_NUMERATOR_SOURCE[borough]] / pop * per
        for borough, pop in ORIGINAL_POPULATION.items()
    }
    return pd.Series(rates, name="original_rate").sort_values(ascending=False)


def original_monthly_average(df: pd.DataFrame) -> pd.Series:
    """Redo the monthly average from cell 87.

    The notebook divided every month’s total by 12, even though
    January through June had one extra year of data.
    """
    return (df["month"].value_counts() / 12).sort_index()


def original_heatmap_layers(
    df: pd.DataFrame, years: tuple[int, int, int] = (2010, 2016, 2022)
) -> dict[str, list[int]]:
    """Redo the three heat maps in Heat-Map.ipynb and return the points in each layer.

    Cell 30 builds the "2016" layer from ``tten``, the 2010 rows, and cells 27 and 32
    add both layers to the same folium map ``m``. So the published "2016" map shows
    the 2010 complaints twice and no 2016 complaints. (On the published page the 2022
    map is a separate map with one layer.) ``years`` gives the three map years; the
    middle map reuses the first year's rows, as in the original.

    >>> df = pd.DataFrame({"year": [2010, 2010, 2016, 2016, 2016, 2022],
    ...                    "Latitude": [40.7] * 6, "Longitude": [-73.9] * 6})
    >>> original_heatmap_layers(df)
    {'2010': [2], '2016': [2, 2], '2022': [1]}
    """
    pts = df.dropna(subset=["Latitude", "Longitude"])
    first, middle, last = years
    tten = pts[pts["year"] == first]
    layer_first = len(tten)
    layer_middle = len(tten)  # cell 30: should have used the middle year's rows
    return {str(first): [layer_first],
            str(middle): [layer_first, layer_middle],  # same map object, layers stack
            str(last): [int((pts["year"] == last).sum())]}


def original_failure_share(insp: pd.DataFrame) -> float:
    """Redo the original's inspection pass/fail split.

    The original labelled every result other than "Passed" as "Failed", so baiting,
    monitoring visits and clean-ups all counted as failed inspections (critique B7).

    >>> insp = pd.DataFrame({"result": ["Passed", "Failed for Rat Activity", "Bait applied",
    ...                                 "Monitoring visit"], "n": [5, 2, 2, 1]})
    >>> original_failure_share(insp)
    0.5
    """
    failed = insp["result"].astype(str).str.strip().str.lower() != "passed"
    return float(insp.loc[failed, "n"].sum() / insp["n"].sum())
