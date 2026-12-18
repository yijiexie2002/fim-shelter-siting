"""Frozen inputs. Positions refer to row-major cell and site indices."""
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np


def _array(name, value, kind):
    a = np.asarray(value)
    if kind == "label":
        if a.dtype.kind != "U" or not a.size or any(not x.strip() for x in a.flat):
            raise ValueError(f"{name} requires nonempty Unicode identifiers")
        return a.copy()
    if kind == "flag":
        if a.dtype.kind not in "iub" or not np.isin(a, [0, 1]).all():
            raise ValueError(f"{name} requires Boolean or binary flags")
        return a.astype(bool)
    if a.dtype.kind not in "iuf" or (a < 0).any() or np.isnan(a).any():
        raise ValueError(f"{name} requires nonnegative numbers")
    if kind != "metres" and not np.isfinite(a).all():
        raise ValueError(f"{name} must be finite")
    if kind == "integer":
        if (a != np.floor(a)).any() or (a >= 2**63).any():
            raise ValueError(f"{name} requires nonnegative integers within int64")
        return a.astype(np.int64)
    return a.astype(float)


@dataclass(frozen=True, eq=False)
class Case:
    labels: np.ndarray
    existing: np.ndarray
    capacity: np.ndarray
    demand: np.ndarray
    od: np.ndarray
    between: np.ndarray
    origin_cell: np.ndarray
    site_cell: np.ndarray
    terminal_m: np.ndarray
    population: np.ndarray
    roof: np.ndarray
    domain: np.ndarray
    unknown: np.ndarray
    uninhabited: np.ndarray
    hazard: np.ndarray
    transitions: np.ndarray

    def __post_init__(self):
        m = np.size(self.labels)
        n = np.size(self.demand)
        grid = np.shape(self.population)
        if len(grid) != 2 or min(grid) <= 0:
            raise ValueError("population must be a nonempty 2D grid")
        size = grid[0] * grid[1]
        schema = {
            "labels": ((m,), "label"),
            "existing": ((m,), "flag"),
            "capacity": ((m,), "integer"),
            "demand": ((n,), "integer"),
            "od": ((n, m), "metres"),
            "between": ((m, m), "metres"),
            "origin_cell": ((n,), "integer"),
            "site_cell": ((m,), "integer"),
            "terminal_m": ((size, m), "metres"),
            "population": (grid, "number"),
            "roof": (grid, "number"),
            "domain": (grid, "flag"),
            "unknown": (grid, "flag"),
            "uninhabited": (grid, "flag"),
            "hazard": (grid, "flag"),
            "transitions": ((*grid, 8), "flag"),
        }
        for name, (shape, kind) in schema.items():
            a = _array(name, getattr(self, name), kind)
            if a.shape != shape:
                raise ValueError(f"{name} must have shape {shape}, got {a.shape}")
            a.flags.writeable = False
            object.__setattr__(self, name, a)
        if len(set(self.labels)) != m:
            raise ValueError("site labels must be unique")
        if not self.demand.any() or sum(map(int, self.demand)) >= 2**63:
            raise ValueError("total demand must be positive and within int64")
        if (self.origin_cell >= size).any() or (self.site_cell >= size).any():
            raise ValueError("cell index outside the grid")
        if (self.population[~self.domain] > 0).any() or not self.domain.any():
            raise ValueError("population must be contained in a nonempty domain")
        if (self.hazard & self.unknown).any():
            raise ValueError("hazard and unknown must be disjoint")

    def save(self, path: str | Path):
        """Write only data arrays. No Python objects or geographic metadata needed."""
        np.savez_compressed(path, **{f.name: getattr(self, f.name) for f in fields(self)})

    @classmethod
    def load(cls, path: str | Path):
        with np.load(path, allow_pickle=False) as data:
            missing = {f.name for f in fields(cls)} - set(data.files)
            if missing:
                raise ValueError(f"missing arrays: {sorted(missing)}")
            return cls(**{f.name: data[f.name] for f in fields(cls)})
