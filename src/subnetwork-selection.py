"""Data-free utilities for transparent station-subnetwork selection.

These functions accept caller-supplied, already-authorized trip records. They do not
embed a study dataset, a station list, experiment outputs, or manuscript values.
"""
from __future__ import annotations

import math
from numbers import Integral, Real

import pandas as pd


def station_incidence(trips: pd.DataFrame, start_column: str, end_column: str) -> pd.Series:
    """Return combined origin/destination incidence by station identifier."""
    endpoints = pd.concat([trips[start_column].astype(object), trips[end_column].astype(object)],
                          ignore_index=True).dropna()
    station_ids = pd.Series((_station_id(value) for value in endpoints), dtype="Int64")
    return station_ids.value_counts().sort_index().sort_values(ascending=False, kind="stable")


def _station_id(value):
    if isinstance(value, bool):
        raise ValueError("boolean station identifiers are invalid")
    if isinstance(value, Integral):
        identifier = int(value)
    elif isinstance(value, str):
        try:
            identifier = int(value, 10)
        except ValueError as exc:
            raise ValueError("station identifiers must be integers or integer strings") from exc
    elif isinstance(value, Real) and math.isfinite(value) and abs(value) < 2**53 and int(value) == value:
        identifier = int(value)
    else:
        raise ValueError("station identifiers must be exact integers; use strings for large identifiers")
    if not -(2**63) <= identifier < 2**63:
        raise ValueError("station identifier is outside the signed 64-bit range")
    return identifier


def top_activity_subnetwork(
    trips: pd.DataFrame,
    start_column: str,
    end_column: str,
    station_count: int,
) -> pd.DataFrame:
    """Select stations by observed incidence; ties use increasing station ID.

    The caller must report that this is a post-hoc demonstration rule unless it was
    specified before outcomes were examined. The function deliberately contains no
    default incidence threshold, because such a threshold is a study-specific choice.
    """
    if isinstance(station_count, bool) or not isinstance(station_count, Integral) or station_count < 1:
        raise ValueError("station_count must be a positive integer")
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
    if isinstance(incidence_threshold, bool) or not isinstance(incidence_threshold, Integral) or incidence_threshold < 0:
        raise ValueError("incidence_threshold must be a nonnegative integer")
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
