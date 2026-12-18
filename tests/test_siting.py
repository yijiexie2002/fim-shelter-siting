"""Regression tests require only Python, NumPy and the synthetic corridor."""
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import numpy as np

from fim_siting import Case, audit_coverage, solve
from fim_siting.admission import Layout
from fim_siting.demo import synthetic
from fim_siting.mobility import Mobility
from fim_siting.search import capacity_bound


def tiny(od, seats, fixed=0, demand=None, between=None):
    """Single cell with independent origin and site network distances."""
    m, n = len(seats), len(od)
    no = np.zeros((1, 1), bool)
    return Case(
        labels=[f"S{i}" for i in range(m)],
        existing=np.arange(m) < fixed, capacity=seats,
        demand=np.ones(n, int) if demand is None else demand,
        od=od, between=np.zeros((m, m)) if between is None else between,
        origin_cell=np.zeros(n, int), site_cell=np.zeros(m, int),
        terminal_m=np.full((1, m), np.inf),
        population=[[80.]], roof=[[1.]], domain=~no,
        unknown=no, uninhabited=no, hazard=no,
        transitions=np.zeros((1, 1, 8), bool),
    )


class SearchTest(unittest.TestCase):
    def test_controlled_all_layouts_and_runs(self):
        case = synthetic()
        fast = solve(case, max_add=4)
        full = solve(case, max_add=4, mode="exhaustive")
        self.assertEqual([["B1", "B2", "B4", "B6"]], fast["solutions"])
        self.assertEqual(fast["solutions"], full["solutions"])
        self.assertEqual((fast["simulations"], fast["ranking_flows"]), (20, 5))
        self.assertEqual((full["simulations"], full["ranking_flows"]), (285, 0))
        self.assertEqual(len(full["evaluated"]), 57)
        reference = {tuple(row["added"]): row["runs"] for row in full["evaluated"]}
        for row in fast["evaluated"]:
            self.assertEqual(row["runs"], reference[tuple(row["added"])])
        admitted = [min(run["admitted"] for run in x["runs"]) for x in fast["evaluated"]]
        self.assertEqual(sorted(admitted), [150, 175, 175, 200])

    def test_65_candidates_audit_and_screening(self):
        case = synthetic(65)
        rows = audit_coverage(case, 4)
        self.assertEqual(sum(row["examined"] for row in rows), 722866)
        self.assertEqual([row["covered"] for row in rows], [0, 0, 0, 0, 4])
        result = solve(case, max_add=4, include_runs=False)
        self.assertEqual(result["evaluated"], [])
        self.assertEqual(result["solutions"], [["B1", "B2", "B4", "B6"]])
        self.assertEqual(result["levels"][-1]["coverage_excluded"], 677036)

    def test_direct_coverage_enumeration(self):
        from unittest.mock import patch
        case = synthetic(65)
        reference = solve(case, max_add=4)
        with patch("fim_siting.search._requirements", side_effect=AssertionError), \
             patch("fim_siting.search.capacity_bound", side_effect=AssertionError), \
             patch.object(Layout, "proxy", side_effect=AssertionError):
            result = solve(case, mode="enum-coverage", max_add=4)
        hit = result["first_hit"]
        self.assertEqual((hit["ordinal"], hit["level_ordinal"]), (45890, 64))
        self.assertEqual(result["enumerated"], 722866)
        self.assertEqual(result["ranking_flows"], 0)
        self.assertEqual(result["solutions"], reference["solutions"])
        self.assertEqual(result["simulations"], 20)
        expected = {tuple(row["added"]): row["runs"] for row in reference["evaluated"]}
        for row in result["evaluated"]:
            self.assertEqual(row["runs"], expected[tuple(row["added"])])

    def test_direct_coverage_finishes_all_levels_without_capacity_filter(self):
        case = tiny([[1, 2, 3]], [1, 2, 2], fixed=1, demand=[2])
        result = solve(case, mode="enum-coverage", max_add=2, seeds=[1])
        self.assertEqual(result["solutions"], [["S1"], ["S2"]])
        self.assertEqual(result["enumerated"], 4)
        self.assertEqual(result["simulations"], 4)
        self.assertEqual(result["first_hit"]["ordinal"], 2)
        self.assertEqual([row["passes"] for row in result["levels"]], [0, 2, 1])

    def test_overlapping_coverage_requirements(self):
        case = tiny([[20, 10, np.inf], [np.inf, 10, 20]], [10]*3)
        self.assertEqual(solve(case, seeds=[7])["solutions"], [["S1"]])

    def test_capacity_can_raise_the_lower_bound(self):
        case = tiny([[10, 20]], [20, 20], demand=[30])
        first = solve(case, max_add=1, seeds=[7])
        self.assertEqual(first["status"], "no_solution_through_limit")
        self.assertEqual(first["levels"][-1]["capacity_excluded"], 2)
        self.assertEqual(solve(case, seeds=[7])["solutions"], [["S0", "S1"]])

    def test_all_minimizers_and_existing_only(self):
        case = tiny([[1, 2, 3]], [1, 2, 2], fixed=1, demand=[2])
        self.assertEqual(solve(case, seeds=[1])["solutions"], [["S1"], ["S2"]])
        enough = replace(case, demand=[1])
        self.assertEqual(solve(enough, seeds=[1])["solutions"], [[]])

    def test_unreachable_demand_is_never_dropped(self):
        case = tiny([[20], [np.inf]], [7], fixed=1, demand=[3, 4])
        fast = solve(case)
        self.assertEqual((fast["demand"], fast["status"]), (7, "infeasible"))
        full = solve(case, mode="exhaustive", seeds=[0])
        self.assertEqual(full["evaluated"][0]["runs"][0]["unserved"], 4)
        self.assertFalse(full["solutions"])

    def test_flow_bound_including_rerouting(self):
        # Augmentation has to move the first origin away from the first site.
        self.assertEqual(capacity_bound([2, 2], [2, 2], [[1, 1], [1, 0]]), 4)
        self.assertEqual(capacity_bound([4, 4], [3, 7], [[1, 0], [1, 1]]), 7)

    def test_random_small_instances_match_exhaustive(self):
        rng = np.random.default_rng(808)
        for _ in range(12):
            od = rng.integers(0, 5, (4, 5)) * 800
            seats = rng.integers(0, 10, 5)
            case = tiny(od, seats, fixed=1, demand=rng.integers(1, 6, 4))
            screened = solve(case, seeds=[3, 5])
            brute = solve(case, seeds=[3, 5], mode="exhaustive")
            self.assertEqual(screened["solutions"], brute["solutions"])

    def test_changing_ranking_cannot_change_membership(self):
        from unittest.mock import patch
        with patch.object(Layout, "proxy", return_value=0.):
            result = solve(synthetic(), max_add=4)
        self.assertEqual(result["solutions"], [["B1", "B2", "B4", "B6"]])
        self.assertEqual(len(result["evaluated"]), 4)


class MovementTest(unittest.TestCase):
    def test_rejection_and_cumulative_limit(self):
        for leg, served in [(500., 50), (500.001, 25), (np.inf, 25)]:
            case = tiny([[2000, 2100]], [25, 50], fixed=2, demand=[50],
                        between=[[0, leg], [leg, 0]])
            layout = Layout(case, [0, 1])
            run = layout.admit(np.array([[1., 0.]]), 1, release_steps=1)
            self.assertEqual(run.rejected_events, 25)
            self.assertEqual(run.admitted, served)
            self.assertLessEqual(run.longest_walk_m, 2500.)

    def test_blocked_alternate_is_not_reachable_via_shortcut(self):
        case = tiny([[10, 2501]], [1, 50], fixed=2, demand=[50])
        run = Layout(case, [0, 1]).admit(np.array([[1., 0.]]), 5)
        self.assertEqual(run.unserved, 49)

    def test_nearest_fallback_and_zero_capacity(self):
        case = tiny([[10, 20, 30]], [0, 20, 10])
        pref = Layout(case, [0, 1, 2]).preference(np.zeros((1, 1)))
        np.testing.assert_array_equal(pref, [[0., 1., 0.]])

    def test_layout_changes_cell_flow_and_no_wraparound(self):
        case = tiny([[1, 1]], [5, 5])
        no = np.zeros((1, 3), bool)
        transitions = np.zeros((1, 3, 8), bool)
        transitions[0, 1:, 0] = True
        case = replace(case, population=[[100., 50., 0.]], roof=[[0., 10., 9.5]],
                       domain=~no, uninhabited=no, unknown=no, hazard=no,
                       transitions=transitions, terminal_m=[[1, 2], [1, 2], [2, 1]],
                       site_cell=[0, 2], origin_cell=[1])
        engine = Mobility(case)
        before = engine.terminal([0], 19)
        after = engine.terminal([0, 1], 19)
        self.assertEqual(before[1, 1], 50.)
        self.assertEqual(after[1, 2], 50.)
        np.testing.assert_array_equal(after.sum(1), case.population.ravel())
        np.testing.assert_array_equal(after, engine.terminal([0, 1], 19))


class InputTest(unittest.TestCase):
    def test_serialization(self):
        case = synthetic()
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "example.npz"
            case.save(path)
            other = Case.load(path)
            self.assertEqual(solve(other, seeds=[3])["solutions"], solve(case, seeds=[3])["solutions"])

    def test_bad_inputs(self):
        case = tiny([[1, 2]], [2, 1])
        for changes in [{"od": [[1., np.nan]]}, {"capacity": [1, -2]},
                        {"labels": ["X", "X"]}, {"site_cell": [1, 0]},
                        {"demand": [1.5]}, {"between": [[0]]}]:
            with self.assertRaises(ValueError):
                replace(case, **changes)
        for kwargs in [{"seeds": []}, {"seeds": [7, 7]}, {"max_add": 3},
                       {"max_walk_m": np.inf}, {"mode": "unknown"}]:
            with self.assertRaises(ValueError):
                solve(case, **kwargs)


if __name__ == "__main__":
    unittest.main()
