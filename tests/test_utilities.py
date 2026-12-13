"""Public-utility tests using only fabricated in-memory fixtures."""

import importlib.util
from pathlib import Path
import sys
import unittest

import pandas as pd

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
from optimization_patches import CachedMILP, build_vectorized_features

spec = importlib.util.spec_from_file_location("subnetwork_selection", SRC / "subnetwork-selection.py")
subnetwork = importlib.util.module_from_spec(spec)
spec.loader.exec_module(subnetwork)


class UtilityTests(unittest.TestCase):
    def test_rank_tie_and_preserve_large_ids(self):
        trips = pd.DataFrame({"s": [3, "2", "9007199254740993", None],
                              "e": pd.array([2, 3, 9007199254740994, None], dtype="Int64")})
        count = subnetwork.station_incidence(trips, "s", "e")
        self.assertEqual(count.to_dict(), {2: 2, 3: 2, 9007199254740993: 1, 9007199254740994: 1})
        self.assertEqual(subnetwork.top_activity_subnetwork(trips, "s", "e", 1)
                         ["station_id"].to_list(), [2])
        self.assertEqual(subnetwork.threshold_summary(trips, "s", "e", 2)
                         ["included_stations"].to_list(), [2])

    def test_fractional_station_id_rejected_not_merged(self):
        trips = pd.DataFrame({"s": [1.1], "e": [1.9]})
        with self.assertRaisesRegex(ValueError, "exact integers"):
            subnetwork.station_incidence(trips, "s", "e")

    def panel(self):
        return pd.DataFrame({
            "station_id": [2, 1, 1, 1, 1],
            "source_month": ["Jan", "Feb", "Jan", "Jan", "Jan"],
            "time_block": ["2026-1-10", "2026-2-2", "2026-1-10", "2026-1-3", "2026-1-2"],
            "departures": [99, 8, 11, 5, 3],
            "arrivals": [51, 10, 6, 5, 1],
            "hour": [0]*5, "dow": [0]*5, "is_weekend": [False]*5,
        })

    def test_nonpadded_input_and_group_boundaries(self):
        flow = self.panel()
        original = flow.copy(deep=True)
        features, names = build_vectorized_features(flow)
        self.assertEqual(features["departures"].to_list(), [8, 3, 5, 11, 99])
        self.assertEqual(features["departures_lag1"].to_list(), [0, 0, 3, 5, 0])
        self.assertEqual(features["departures_lag2"].to_list(), [0, 0, 0, 3, 0])
        self.assertEqual(features["departures_roll3"].to_list(), [0, 0, 3, 4, 0])
        self.assertEqual(features["arrivals_roll3"].to_list(), [0, 0, 1, 3, 0])
        self.assertEqual(features["day"].to_list(), [2, 2, 3, 10, 10])
        self.assertEqual(len(names), 17)
        pd.testing.assert_frame_equal(flow, original)

    def test_missing_and_duplicate_time_blocks_are_rejected(self):
        flow = self.panel()
        with self.assertRaisesRegex(ValueError, "must be unique"):
            build_vectorized_features(pd.concat([flow, flow.iloc[[0]]]))
        flow.loc[0, "time_block"] = None
        with self.assertRaisesRegex(ValueError, "valid timestamps"):
            build_vectorized_features(flow)

    def test_fixed_interval_validates_elapsed_spacing_per_group(self):
        flow = self.panel()
        flow["time_block"] = ["2026-01-01 10:00", "2026-02-01 17:00", "2026-01-01 02:00",
                              "2026-01-01 01:00", "2026-01-01 00:00"]
        strict, names = build_vectorized_features(flow, expected_interval="1h")
        default, default_names = build_vectorized_features(flow)
        pd.testing.assert_frame_equal(strict, default)
        self.assertEqual(names, default_names)
        self.assertEqual(strict["departures_lag1"].to_list(), [0, 0, 3, 5, 0])
        for bad_time in ("2026-01-01 03:00", "2026-01-01 01:30"):
            with self.subTest(bad_time=bad_time):
                off_cadence = flow.assign(time_block=flow["time_block"].replace(
                    "2026-01-01 02:00", bad_time))
                self.assertEqual(build_vectorized_features(off_cadence)[0]["departures_lag1"]
                                 .to_list(), [0, 0, 3, 5, 0])
                with self.assertRaisesRegex(ValueError, "1 spacing mismatch"):
                    build_vectorized_features(off_cadence, expected_interval="1h")

    def test_fixed_interval_with_dst_uses_elapsed_not_wall_time(self):
        flow = self.panel().iloc[2:].copy()
        flow["time_block"] = pd.date_range("2026-03-08 01:00", periods=3,
                                          freq="1h", tz="America/New_York")
        flow["source_month"] = "Mar"
        out, _ = build_vectorized_features(flow, expected_interval=pd.Timedelta(hours=1))
        self.assertEqual(out["time_block"].dt.hour.to_list(), [1, 3, 4])
        self.assertEqual(out["departures_lag1"].to_list(), [0, 11, 5])

    def test_fixed_interval_rejects_invalid_duration(self):
        for step in (False, 3600, "0h", "-1h", "1M", "NaT", "not a duration"):
            with self.subTest(step=step), self.assertRaisesRegex(ValueError, "positive fixed"):
                build_vectorized_features(self.panel(), expected_interval=step)

    def test_milp_cutoffs_and_capacity(self):
        ids = ["A", "B", "C"]
        distances = {("A","B"):2, ("A","C"):5, ("B","A"):2,
                     ("B","C"):1, ("C","A"):5, ("C","B"):1}
        model = CachedMILP(ids, distances, {}, n_vehicles=1, vehicle_cap=2, emission_factor=1)
        moves, solved = model.solve([0, 3, 2], [5, 0, 0], carbon_budget=3)
        self.assertEqual(moves, [("A", "B", 1)])
        # Independent enumeration: only A supplies and all arcs from A have cost >=2.
        # One A->B transfer is feasible, one A->C exceeds budget, all double transfers exceed it.
        self.assertAlmostEqual(solved.fun, 402.002)
        moves, solved = model.solve([0, 3, 2], [5, 0, 0])
        self.assertEqual(moves, [("A", "B", 2)])
        self.assertAlmostEqual(solved.fun, 304.004)

    def test_single_station_and_reject_invalid_inputs(self):
        model = CachedMILP([10], {}, {})
        moves, solved = model.solve([2], [0])
        self.assertEqual(moves, [])
        self.assertTrue(solved.success)
        self.assertEqual(solved.fun, 200)
        for bad in ([1.9], [[1]], [float("nan")], [-1]):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "integer counts"):
                model.solve(bad, [0])
        with self.assertRaisesRegex(ValueError, "carbon_budget"):
            model.solve([2], [0], carbon_budget=-1)
        with self.assertRaisesRegex(ValueError, "unique station"):
            CachedMILP([10,10], {}, {})
        with self.assertRaisesRegex(ValueError, "missing distance"):
            CachedMILP([10,11], {}, {})


if __name__ == "__main__":
    unittest.main()
