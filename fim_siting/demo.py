"""Fictional street corridor. No coordinates, identifiers or records from a study."""
import numpy as np

from .case import Case


def synthetic(candidate_count=6):
    """Four separated districts, two of which have a congested existing site."""
    if candidate_count not in (6, 65):
        raise ValueError("demo supports 6 or 65 candidates")
    extra = candidate_count - 6
    origins = np.array([1000, 6600, 10050, 12000, 17600, 21050, 23000, 31000])
    # Alternatives close to an already served group cannot cover a remote group.
    sites = np.array([9000, 20000, 1250, 10800, 12500, 21800, 23500, 31250]
                     + [7800 + i*12 for i in range(extra)])
    centers = np.arange(33) * 1000
    rows = (1, len(centers))
    domain = np.ones(rows, dtype=bool)
    empty = np.zeros(rows, dtype=bool)
    # Background movements in the grid do not add people to the shelter demand.
    population = np.zeros(rows)
    population[0, [1, 7, 10, 12, 18, 21, 23, 31]] = 100.
    population[0, [0, 10, 21]] = [350., 240., 220.]
    roof = np.zeros(rows)
    roof[0, [1, 7, 10, 12, 18, 21, 23, 31]] = [4, 6, 10, 7, 8, 12, 5, 9]
    hazard = np.zeros(rows, dtype=bool)
    hazard[0, [0, 9, 20]] = True
    return Case(
        labels=np.array(["A1", "A2"] + [f"B{i+1}" for i in range(candidate_count)]),
        existing=np.arange(len(sites)) < 2,
        capacity=np.array([25, 25, 25, 50, 50, 50, 50, 25] + [25]*extra),
        demand=np.full(len(origins), 25),
        od=np.abs(origins[:, None]-sites),
        between=np.abs(sites[:, None]-sites),
        origin_cell=(origins+500)//1000,
        site_cell=(sites+500)//1000,
        terminal_m=np.abs(centers[:, None]-sites),
        population=population, roof=roof, domain=domain,
        unknown=empty, uninhabited=empty, hazard=hazard,
        transitions=np.ones((*rows, 8), dtype=bool),
    )
