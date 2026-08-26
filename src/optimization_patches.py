"""Generic optimization utilities for reproducible bike-rebalancing studies.

This public module contains no project data or project-specific results.
"""
from __future__ import annotations
from dataclasses import dataclass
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
        self.pos = {s: i for i, s in enumerate(self.ids)}
        self.pairs = np.array([(i, j) for i in range(self.n) for j in range(self.n) if i != j], dtype=int)
        self.m = len(self.pairs)
        self.distance = np.array([self.distance_matrix[(self.ids[i], self.ids[j])] for i, j in self.pairs], dtype=float)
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
        need = np.asarray(need, dtype=float)
        supply = np.asarray(supply, dtype=float)
        if len(need) != self.n or len(supply) != self.n:
            raise ValueError("need and supply must match station_ids")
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

def build_vectorized_features(flow: pd.DataFrame):
    """Build chronological lag and rolling features without row-wise iteration."""
    x = flow.sort_values(['station_id', 'source_month', 'time_block']).copy()
    group = x.groupby(['station_id', 'source_month'], sort=False)
    for col in ['departures', 'arrivals']:
        x[f'{col}_lag1'] = group[col].shift(1)
        x[f'{col}_lag2'] = group[col].shift(2)
        x[f'{col}_lag24'] = group[col].shift(24)
        x[f'{col}_roll3'] = group[col].transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
        x[f'{col}_roll24'] = group[col].transform(lambda s: s.shift(1).rolling(24, min_periods=1).mean())
    dt = pd.to_datetime(x['time_block'])
    x['month'] = dt.dt.month
    x['day'] = dt.dt.day
    x['weekofyear'] = dt.dt.isocalendar().week.astype('int16')
    features = ['station_id', 'hour', 'dow', 'is_weekend', 'month', 'day', 'weekofyear',
                'departures_lag1', 'departures_lag2', 'departures_lag24', 'departures_roll3',
                'departures_roll24', 'arrivals_lag1', 'arrivals_lag2', 'arrivals_lag24',
                'arrivals_roll3', 'arrivals_roll24']
    x[features] = x[features].replace([np.inf, -np.inf], np.nan).fillna(0)
    return x, features
