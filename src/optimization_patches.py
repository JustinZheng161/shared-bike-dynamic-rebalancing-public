"""Generic optimization utilities for reproducible bike-rebalancing studies.

This public module contains no project data or project-specific results.
"""
from __future__ import annotations
from dataclasses import dataclass
from datetime import timedelta
from numbers import Integral
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, lil_matrix, vstack
from scipy.optimize import LinearConstraint, Bounds, milp

@dataclass
class CachedMILP:
    """Reusable event-level MILP structure.

    The model uses recipient equality constraints, donor supply limits, a shared
    transfer-capacity constraint, and optional carbon-budget accounting. Caller
    code supplies inventories, needs, supplies, station IDs, and distances.
    """
    station_ids: list
    distance_matrix: dict
    capacities: dict
    vehicle_cap: int = 20
    n_vehicles: int = 3
    emission_factor: float = 0.249

    def __post_init__(self):
        self.ids = list(self.station_ids)
        self.n = len(self.ids)
        if not self.n or len(set(self.ids)) != self.n:
            raise ValueError("station_ids must contain at least one unique station")
        for name in ("vehicle_cap", "n_vehicles"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        self.emission_factor = _nonnegative_scalar(self.emission_factor, "emission_factor")
        self.pos = {s: i for i, s in enumerate(self.ids)}
        self.pairs = np.array([(i, j) for i in range(self.n) for j in range(self.n) if i != j],
                              dtype=int).reshape(-1, 2)
        self.m = len(self.pairs)
        try:
            self.distance = np.array([self.distance_matrix[(self.ids[i], self.ids[j])]
                                      for i, j in self.pairs], dtype=float)
        except KeyError as exc:
            raise ValueError(f"missing distance for station pair {exc.args[0]!r}") from exc
        if not np.isfinite(self.distance).all() or (self.distance < 0).any():
            raise ValueError("distances must be finite and nonnegative")
        A = lil_matrix((2 * self.n + 1, self.m + self.n), dtype=float)
        for k, (i, j) in enumerate(self.pairs):
            A[j, k] = 1.0
            A[self.n + i, k] = 1.0
        for i in range(self.n):
            A[i, self.m + i] = 1.0
        A[2 * self.n, :self.m] = 1.0
        self.A = csr_matrix(A)
        self.lb_template = np.full(2 * self.n + 1, -np.inf)
        self.ub_template = np.full(2 * self.n + 1, np.inf)
        self.ub_template[2 * self.n] = self.vehicle_cap * self.n_vehicles

    def solve(self, need, supply, carbon_budget=None, carbon_weight=1.0):
        need = _counts(need, self.n, "need")
        supply = _counts(supply, self.n, "supply")
        carbon_weight = _nonnegative_scalar(carbon_weight, "carbon_weight")
        if carbon_budget is not None:
            carbon_budget = _nonnegative_scalar(carbon_budget, "carbon_budget")
        c = np.r_[self.distance * self.emission_factor * carbon_weight + 0.001 * self.distance,
                   np.full(self.n, 100.0)]
        lb = self.lb_template.copy(); ub = self.ub_template.copy()
        lb[:self.n] = need; ub[:self.n] = need
        ub[self.n:2 * self.n] = supply
        A = self.A
        if carbon_budget is not None:
            carbon_row = csr_matrix(np.r_[self.distance * self.emission_factor, np.zeros(self.n)].reshape(1, -1))
            A = vstack([A, carbon_row], format='csr')
            lb = np.r_[lb, -np.inf]; ub = np.r_[ub, carbon_budget]
        bounds = Bounds(np.zeros(self.m + self.n), np.r_[np.full(self.m, np.inf), need])
        result = milp(c, integrality=np.ones(self.m + self.n), bounds=bounds,
                      constraints=LinearConstraint(A, lb, ub), options={'mip_rel_gap': 0.0})
        if not result.success:
            return [], result
        q = np.rint(result.x[:self.m]).astype(int)
        moves = [(self.ids[i], self.ids[j], int(v)) for (i, j), v in zip(self.pairs, q) if v > 0]
        return moves, result

def _nonnegative_scalar(value, name):
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be finite and nonnegative") from exc
    if not np.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return value


def _counts(values, n, name):
    values = np.asarray(values, dtype=float)
    if (values.shape != (n,) or not np.isfinite(values).all()
            or (values < 0).any() or (values >= 2**53).any()
            or not np.equal(values, np.rint(values)).all()):
        raise ValueError(f"{name} must match station_ids and contain nonnegative integer counts")
    return values


def _fixed_step(value):
    if not isinstance(value, (str, timedelta, pd.Timedelta)):
        raise ValueError("expected_interval must be a positive fixed duration, e.g. '1h'")
    try:
        step = pd.Timedelta(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("expected_interval must be a positive fixed duration, e.g. '1h'") from exc
    if pd.isna(step) or step <= pd.Timedelta(0):
        raise ValueError("expected_interval must be a positive fixed duration, e.g. '1h'")
    return step


def build_vectorized_features(flow: pd.DataFrame, *, expected_interval=None):
    """Build prior-row lags within each station-month.

    Supply a positive fixed ``expected_interval`` to reject gaps and off-cadence
    observations instead of treating the preceding recorded row as the previous
    time slot. No input rows are added or imputed.
    """
    step = None if expected_interval is None else _fixed_step(expected_interval)
    # Parse timestamps before sorting; input strings do not always sort chronologically.
    group_keys = ["station_id", "source_month"]
    if flow[group_keys].isna().any().any():
        raise ValueError("station_id and source_month must be present")
    x = flow.copy()
    timestamp = object()  # Can't collide with any caller's named columns.
    try:
        x[timestamp] = pd.to_datetime(x["time_block"], format="mixed")
        # Mixed timezone offsets cannot be ordered while preserving local day/month.
        if not pd.api.types.is_datetime64_any_dtype(x[timestamp]):
            raise ValueError("mixed timezone offsets")
        if x[timestamp].isna().any():
            raise ValueError("missing time_block")
    except (AttributeError, ValueError) as exc:
        raise ValueError("time_block must contain valid timestamps on a common time basis") from exc
    order = [*group_keys, timestamp]
    if x.duplicated(order).any():
        raise ValueError("time_block must be unique within each station and source_month")
    x = x.sort_values(order)
    group = x.groupby(group_keys, sort=False, observed=True)
    if step is not None:
        # Within-group elapsed time, not the apparent wall-clock difference at DST.
        elapsed = group[timestamp].diff()
        out_of_step = elapsed.notna() & elapsed.ne(step)
        n_breaks = int(out_of_step.sum())
        if n_breaks:
            raise ValueError(f"expected_interval {step}: {n_breaks} spacing mismatch(es) "
                             "within station/source_month groups")
    for col in ['departures', 'arrivals']:
        x[f'{col}_lag1'] = group[col].shift(1)
        x[f'{col}_lag2'] = group[col].shift(2)
        x[f'{col}_lag24'] = group[col].shift(24)
        x[f'{col}_roll3'] = group[col].transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
        x[f'{col}_roll24'] = group[col].transform(lambda s: s.shift(1).rolling(24, min_periods=1).mean())
    dt = x.pop(timestamp)
    x['month'] = dt.dt.month
    x['day'] = dt.dt.day
    x['weekofyear'] = dt.dt.isocalendar().week.astype('int16')
    features = ['station_id', 'hour', 'dow', 'is_weekend', 'month', 'day', 'weekofyear',
                'departures_lag1', 'departures_lag2', 'departures_lag24', 'departures_roll3',
                'departures_roll24', 'arrivals_lag1', 'arrivals_lag2', 'arrivals_lag24',
                'arrivals_roll3', 'arrivals_roll24']
    x[features] = x[features].replace([np.inf, -np.inf], np.nan).fillna(0)
    return x, features
