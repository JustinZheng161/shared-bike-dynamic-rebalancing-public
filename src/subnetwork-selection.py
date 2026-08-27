"""Data-free utilities for transparent station-subnetwork selection.

These functions accept caller-supplied, already-authorized trip records. They do not
embed a study dataset, a station list, experiment outputs, or manuscript values.
"""
from __future__ import annotations

import pandas as pd


def station_incidence(trips: pd.DataFrame, start_column: str, end_column: str) -> pd.Series:
    """Return combined origin/destination incidence by station identifier."""
    counts = pd.concat([trips[start_column], trips[end_column]], ignore_index=True)
    return counts.dropna().astype(int).value_counts().sort_values(ascending=False)


def top_activity_subnetwork(
    trips: pd.DataFrame,
    start_column: str,
    end_column: str,
    station_count: int,
) -> pd.DataFrame:
    """Select the top-N stations by combined observed origin/destination incidence.

    The caller must report that this is a post-hoc demonstration rule unless it was
    specified before outcomes were examined. The function deliberately contains no
    default incidence threshold, because such a threshold is a study-specific choice.
    """
    if station_count < 1:
        raise ValueError("station_count must be positive")
    incidence = station_incidence(trips, start_column, end_column)
    selected = incidence.head(station_count).rename_axis("station_id").reset_index(name="trip_incidence")
    selected["selection_rank"] = range(1, len(selected) + 1)
    return selected


def threshold_summary(
    trips: pd.DataFrame,
    start_column: str,
    end_column: str,
    incidence_threshold: int,
) -> pd.DataFrame:
    """Return a reproducible inclusion summary for a caller-chosen threshold."""
    if incidence_threshold < 0:
        raise ValueError("incidence_threshold must be nonnegative")
    incidence = station_incidence(trips, start_column, end_column)
    included = incidence[incidence >= incidence_threshold]
    return pd.DataFrame(
        [{
            "incidence_threshold": incidence_threshold,
            "candidate_stations": int(len(incidence)),
            "included_stations": int(len(included)),
            "excluded_stations": int(len(incidence) - len(included)),
            "rule_status": "caller must state whether this threshold was preregistered or post-hoc",
        }]
    )
