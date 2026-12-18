"""The optional backend has its own parity checks after explicit compilation."""
from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np

from fim_siting import solve
from fim_siting.demo import synthetic
from fim_siting.mobility import Mobility
from fim_siting.native import NativeMobility, library_path


def random_grid(rows, cols, seed):
    rng = np.random.default_rng(seed)
    shape = (rows, cols)
    size = rows * cols
    case = synthetic(6)
    domain = rng.random(shape) > .13
    domain[0, 0] = True
    unknown = rng.random(shape) < .08
    hazard = (rng.random(shape) < .24) & ~unknown
    population = np.where(domain, rng.random(shape)*275, 0.)
    return replace(
        case, population=population, domain=domain, unknown=unknown,
        uninhabited=rng.random(shape) < .05, hazard=hazard,
        roof=rng.random(shape)*100, transitions=rng.random((*shape, 8)) > .23,
        origin_cell=rng.integers(size, size=len(case.demand)),
        site_cell=rng.integers(size, size=len(case.capacity)),
        terminal_m=rng.random((size, len(case.capacity))) * 1000,
    )


class SelectionTest(unittest.TestCase):
    def test_default_backend_never_attempts_to_compile_or_load(self):
        with patch("fim_siting.native.build", side_effect=AssertionError), \
             patch("fim_siting.native._load", side_effect=AssertionError):
            result = solve(synthetic(), max_add=4, seeds=[6])
        self.assertEqual(result["backend"], "numpy")
        self.assertEqual(result["numpy_fallbacks"], 0)
        with self.assertRaises(ValueError):
            solve(synthetic(), backend="other")


@unittest.skipUnless(library_path().is_file(), "build with python -m fim_siting.native --build")
class BackendTest(unittest.TestCase):
    def test_arbitrary_grid_dimensions_and_masks(self):
        for i, shape in enumerate(((1, 1), (6, 1), (1, 9), (3, 5), (7, 3), (13, 17))):
            case = random_grid(*shape, seed=23+i)
            py, cpp = Mobility(case), NativeMobility(case)
            for seed in (2, 6, 23):
                with self.subTest(shape=shape, seed=seed):
                    a = py.terminal((0, 1, 3), seed)
                    b = cpp.terminal((0, 1, 3), seed)
                    np.testing.assert_array_equal(a, b)
            self.assertEqual(cpp.fallbacks, 0)

    def test_exact_tie_restarts_numpy_from_same_seed(self):
        case = random_grid(1, 3, 8)
        empty = np.zeros((1, 3), bool)
        case = replace(case, population=[[0., 200., 0.]], roof=[[1., 0., 1.]],
                       domain=~empty, unknown=empty, hazard=empty, uninhabited=empty,
                       transitions=np.ones((1, 3, 8), bool))
        py, cpp = Mobility(case), NativeMobility(case)
        for seed in (7, 20, 917):
            np.testing.assert_array_equal(py.terminal((), seed), cpp.terminal((), seed))
        self.assertEqual(cpp.fallbacks, 3)

    def test_partial_packet_and_repeated_visit(self):
        case = random_grid(1, 3, 11)
        empty = np.zeros((1, 3), bool)
        case = replace(case, population=[[100., 65., 0.]], roof=[[0., 10., 0.]],
                       domain=~empty, unknown=empty, uninhabited=empty, hazard=empty,
                       transitions=np.ones((1, 3, 8), bool))
        expected = Mobility(case).terminal((), 2)
        self.assertEqual(expected[0, 1], 35.)
        cpp = NativeMobility(case)
        np.testing.assert_array_equal(expected, cpp.terminal((), 2))
        self.assertEqual(cpp.fallbacks, 0)

    def test_65_candidates_and_both_search_orders(self):
        case = synthetic(65)
        reference = None
        for backend in ("numpy", "cpp"):
            for mode in ("screened", "enum-coverage"):
                result = solve(case, mode=mode, backend=backend, max_add=4)
                self.assertEqual(result["numpy_fallbacks"], 0)
                self.assertEqual(result["solutions"], [["B1", "B2", "B4", "B6"]])
                self.assertEqual(result["simulations"], 20)
                records = {tuple(row["added"]): row["runs"] for row in result["evaluated"]}
                if reference is None:
                    reference = records
                self.assertEqual(records, reference)


if __name__ == "__main__":
    unittest.main()
