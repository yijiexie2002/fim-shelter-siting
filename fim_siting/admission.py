"""Coarse terminal flows, origin-specific preferences and person-level admission."""
from collections import defaultdict
from dataclasses import dataclass
from hashlib import blake2b, sha256
import json
from math import ceil

import numpy as np

from .case import Case


@dataclass(frozen=True)
class Run:
    seed: int
    admitted: int
    unserved: int
    rejected_events: int
    longest_walk_m: float
    mean_admitted_m: float | None
    release_sha256: str
    preference_sha256: str
    allocation_sha256: str


def _digest(array):
    return sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def _lottery(seed, person, tag):
    """Fixed uniforms independently addressable by event and interval start."""
    key = f"{seed}|{person}|{tag}".encode("ascii")
    return int.from_bytes(blake2b(key, digest_size=8).digest(), "big") / 2**64


@dataclass(slots=True)
class Group:
    origin: int
    first: int
    end: int
    visited: tuple = ()
    walked: float = 0.


class Layout:
    """All sites remain in input order, including distance tie breaks."""

    def __init__(self, case: Case, opened, max_walk_m: float = 2500.):
        self.opened = tuple(sorted(opened))
        ix = list(self.opened)
        self.limit = max_walk_m
        self.capacity = case.capacity[ix]
        self.demand = case.demand
        self.od = case.od[:, ix]
        self.between = case.between[np.ix_(ix, ix)]
        self.terminal_m = case.terminal_m[:, ix]
        self.eligible = (self.od <= self.limit) & (self.capacity > 0)
        self.cells = case.origin_cell

    def preference(self, flow):
        """Map each terminal to the nearest reachable open shelter for each origin."""
        result = np.zeros_like(self.od)
        if not self.opened:
            return result
        for cell in np.unique(self.cells):
            rows = np.flatnonzero(self.cells == cell)
            terminals = np.flatnonzero(flow[cell] > 0)
            if len(terminals):
                masses = flow[cell, terminals]
                weights = masses / masses.sum()
            else:
                terminals, weights = [cell], [1.]
            allowed = self.eligible[rows]
            can_choose = allowed.any(axis=1)
            fallback = np.where(allowed, self.od[rows], np.inf).argmin(axis=1)
            for dest, w in zip(terminals, weights):
                costs = np.where(allowed, self.terminal_m[dest], np.inf)
                pick = np.where(np.isfinite(costs).any(axis=1), costs.argmin(1), fallback)
                result[rows[can_choose], pick[can_choose]] += w
        if not np.allclose(result.sum(1), self.eligible.any(axis=1)):
            raise ArithmeticError("preference weights are inconsistent with reachability")
        return result

    def proxy(self, flow):
        """Eight static redistribution rounds. Used for ordering only."""
        probability = self.preference(flow)
        seats = self.capacity.astype(float)
        left = self.demand.astype(float)
        served = 0.
        for _ in range(8):
            available = seats > 1e-9
            weights = probability * available
            totals = weights.sum(1)
            share = np.zeros_like(probability)
            use = (totals > 0) & (left > 1e-9)
            share[use] = weights[use] / totals[use, None]
            choices = self.eligible & available
            other = np.flatnonzero(~use & (left > 1e-9) & choices.any(1))
            if len(other):
                nearest = np.where(choices[other], self.od[other], np.inf).argmin(1)
                share[other, nearest] = 1.
            if not use.any() and not len(other):
                break
            requests = left[:, None] * share
            totals = requests.sum(0)
            accepted = np.minimum(seats, totals)
            ratio = np.divide(accepted, totals, out=np.zeros_like(totals), where=totals > 0)
            actual = requests * ratio
            seats -= accepted
            left -= actual.sum(1)
            served += actual.sum()
            probability[:, ratio < 1 - 1e-9] = 0.
        return float(served)

    def admit(self, preference, seed, *, cohort_size=50, release_steps=4, step_m=250.):
        """Simultaneous choices see occupied seats, never future arrivals."""
        if min(cohort_size, release_steps, step_m) <= 0 or not np.isfinite(step_m):
            raise ValueError("cohort size, release steps and walking step must be positive")
        if (preference.shape != self.od.shape or not np.isfinite(preference).all()
                or (preference < 0).any() or preference[~self.eligible].any()):
            raise ValueError("invalid preference")
        pending = defaultdict(list)
        arrivals = defaultdict(list)
        manifest = []
        cursor = 0
        for row, count in enumerate(map(int, self.demand)):
            for group_start in range(cursor, cursor+count, cohort_size):
                group_end = min(cursor+count, group_start+cohort_size)
                release = int(_lottery(seed, group_start, "release") * release_steps)
                manifest.append((row, group_start, group_end, release))
                pending[release].append(Group(row, group_start, group_end))
            cursor += count
        free = self.capacity.copy()
        allocation = np.zeros(self.od.shape, np.int64)
        failed = np.zeros_like(self.demand)
        finished = []
        longest = 0.
        rejected = 0
        metres, weights = [], []
        while pending or arrivals:
            tick = min(min(pending, default=np.inf), min(arrivals, default=np.inf))
            waiting = []
            # A partially accepted cohort keeps the remaining consecutive people.
            incoming = arrivals.pop(tick, [])
            incoming.sort(key=lambda g: _lottery(seed, g.first, f"arrival:{tick}"))
            for group in incoming:
                site = group.visited[-1]
                accepted = min(group.end-group.first, int(free[site]))
                if accepted:
                    finished.append((group.first, group.first+accepted))
                    group.first += accepted
                    allocation[group.origin, site] += accepted
                    free[site] -= accepted
                    metres.append(group.walked)
                    weights.append(accepted)
                if group.first < group.end:
                    rejected += group.end-group.first
                    waiting.append(group)
            waiting.extend(pending.pop(tick, []))
            waiting.sort(key=lambda g: _lottery(seed, g.first, f"order:{tick}"))
            for group in waiting:
                row = group.origin
                legs = self.between[group.visited[-1]] if group.visited else self.od[row]
                valid = self.eligible[row] & (free > 0) & (group.walked+legs <= self.limit)
                valid[list(group.visited)] = False
                candidates = np.flatnonzero(valid)
                if not len(candidates):
                    failed[row] += group.end-group.first
                    finished.append((group.first, group.end))
                    continue
                scores = preference[row, candidates]
                if scores.sum() > 0:
                    u = _lottery(seed, group.first, f"choice:{tick}:{len(group.visited)}")
                    cdf = (scores/scores.sum()).cumsum()
                    where = min(int(np.searchsorted(cdf, u)), len(candidates)-1)
                else:
                    where = int(legs[candidates].argmin())
                site = int(candidates[where])
                distance = float(legs[site])
                group.visited += (site,)
                group.walked += distance
                longest = max(longest, group.walked)
                arrivals[tick + max(1, ceil(distance/step_m))].append(group)

        cursor = 0
        for first, end in sorted(finished):
            if first != cursor or first >= end:
                raise ArithmeticError("duplicate or missing identities")
            cursor = end
        if (cursor != int(self.demand.sum()) or longest > self.limit or (free < 0).any()
                or not np.array_equal(allocation.sum(0)+free, self.capacity)
                or not np.array_equal(allocation.sum(1)+failed, self.demand)):
            raise ArithmeticError("admission invariant violated")
        n = int(allocation.sum())
        return Run(seed, n, int(failed.sum()), rejected, longest,
                   float(np.dot(metres, weights)/n) if n else None,
                   sha256(json.dumps(manifest).encode()).hexdigest(),
                   _digest(preference), _digest(allocation))
