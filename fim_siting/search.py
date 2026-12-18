"""Exact minimum-cardinality search under a fixed simulated all-person target."""
from collections import Counter, deque
from dataclasses import asdict
from itertools import combinations, product
from math import comb, isfinite
from numbers import Integral
from time import perf_counter

import numpy as np

from .admission import Layout
from .case import Case
from .mobility import Mobility

DESIGN_SEEDS = tuple(range(501, 506))


def capacity_bound(demand, capacity, allowed):
    """Integer bipartite maximum flow. Merge identical reachable sets first."""
    demand_types = Counter()
    for n, valid in zip(demand, allowed):
        if n:
            demand_types[tuple(map(int, np.flatnonzero(valid)))] += int(n)

    # Nodes 0 and 1 are the source and sink. Residual edges include reversals.
    offset = 2 + len(capacity)
    residual = [{} for _ in range(offset + len(demand_types))]

    def arc(i, j, seats):
        residual[i][j] = seats
        residual[j][i] = 0

    for j, seats in enumerate(capacity, 2):
        arc(j, 1, int(seats))
    for i, (targets, n) in enumerate(demand_types.items(), offset):
        arc(0, i, n)
        for site in targets:
            arc(i, 2+site, n)
    total = 0
    while True:
        queue = deque([0])
        parent = {0: None}
        while queue and 1 not in parent:
            i = queue.popleft()
            for j, seats in residual[i].items():
                if seats and j not in parent:
                    parent[j] = i
                    queue.append(j)
        if 1 not in parent:
            return total
        v = 1
        path = []
        while v != 0:
            u = parent[v]
            path.append((u, v))
            v = u
        amount = min(residual[i][j] for i, j in path)
        for i, j in path:
            residual[i][j] -= amount
            residual[j][i] += amount
        total += amount


def _requirements(case, limit):
    reach = (case.od <= limit) & (case.capacity > 0)
    uncovered = (case.demand > 0) & ~reach[:, case.existing].any(1)
    requirements = {frozenset(map(int, np.flatnonzero(row))) for row in reach[uncovered]}
    # A disjoint subfamily is always a valid bound, even if not the largest one.
    used, disjoint = set(), []
    for group in sorted(requirements, key=lambda g: (len(g), sorted(g))):
        if group and used.isdisjoint(group):
            used.update(group)
            disjoint.append(tuple(sorted(group)))
    return requirements, disjoint


def _limits(case, max_add, limit):
    count = int((~case.existing).sum())
    if max_add is None:
        max_add = count
    if not isinstance(max_add, Integral) or not 0 <= max_add <= count:
        raise ValueError("max_add must be an integer between 0 and candidate count")
    if not isfinite(limit) or limit < 0:
        raise ValueError("max_walk_m must be nonnegative and finite")
    return int(max_add)


def audit_coverage(case: Case, max_add: int, max_walk_m=2500.):
    """Separate enumeration. Tests geometric coverage only, never the FIM target."""
    max_add = _limits(case, max_add, max_walk_m)
    ids = np.flatnonzero(~case.existing)
    masks = set()
    for n, distances in zip(case.demand, case.od):
        if not n:
            continue
        ok = (distances <= max_walk_m) & (case.capacity > 0)
        if not ok[case.existing].any():
            masks.add(sum(1 << bit for bit, j in enumerate(ids) if ok[j]))
    layers = []
    for k in range(max_add+1):
        seen = accepted = 0
        for choice in combinations(range(len(ids)), k):
            seen += 1
            selected = sum(1 << index for index in choice)
            if all(selected & requirement for requirement in masks):
                accepted += 1
        if seen != comb(len(ids), k):
            raise ArithmeticError("incomplete coverage enumeration")
        layers.append({"added": k, "examined": seen, "covered": accepted,
                       "excluded": seen - accepted})
    return layers


def _covered_layouts(pool, original_reach, extra_reach):
    """Visit all combinations in input order. No grouping or flow bound."""
    for position, subset in enumerate(pool, 1):
        hits = original_reach
        for idx in subset:
            hits = hits | extra_reach[idx]
        if hits.all():
            yield subset, None, position


def solve(case: Case, *, mode="screened", seeds=DESIGN_SEEDS,
          max_add=None, max_walk_m=2500., include_runs=True, backend="numpy"):
    """Finish every layout at the first successful level. Return every minimizer."""
    started = perf_counter()
    if backend == "numpy":
        engine_class = Mobility
    elif backend == "cpp":
        from .native import NativeMobility
        engine_class = NativeMobility
    else:
        raise ValueError("backend must be numpy or cpp")
    if mode not in ("screened", "exhaustive", "enum-coverage"):
        raise ValueError("mode must be screened, exhaustive or enum-coverage")
    seeds = tuple(seeds)
    if not seeds or len(set(seeds)) != len(seeds) or any(
            not isinstance(s, Integral) or s < 0 for s in seeds):
        raise ValueError("use distinct nonnegative integer seeds")
    seeds = tuple(map(int, seeds))
    max_add = _limits(case, max_add, max_walk_m)
    original = tuple(map(int, np.flatnonzero(case.existing)))
    candidates = tuple(map(int, np.flatnonzero(~case.existing)))
    target = int(case.demand.sum())
    screened = mode == "screened"
    enumerated = mode == "enum-coverage"
    if enumerated:
        # A Boolean entry per positive-demand origin, even for identical rows.
        reachable = (case.od[case.demand > 0] <= max_walk_m) & (case.capacity > 0)
        original_reach = reachable[:, case.existing].any(axis=1)
        extra_reach = np.ascontiguousarray(reachable.T)
    visited = 0
    first_hit = None
    requirements, groups = _requirements(case, max_walk_m) if screened else (set(), [])
    no_route = frozenset() in requirements
    lower = len(groups)
    engine = baseline = None
    levels, evaluated, solutions = [], [], []
    minimum = None
    calls = 0

    def names(subset):
        return [str(case.labels[j]) for j in subset]

    for k in range(max_add+1):
        total = comb(len(candidates), k)
        offset = visited
        if not screened:
            visited += total
        if screened and (k < lower or no_route):
            levels.append({"added": k, "layouts": total, "coverage_excluded": total,
                           "capacity_excluded": 0, "simulated": 0, "passes": 0})
            continue
        if screened and k == lower:
            # At the bound, each disjoint set must contribute exactly one member.
            pool = (tuple(sorted(subset)) for subset in product(*groups))
        else:
            pool = combinations(candidates, k)

        if screened:
            ordered = []
            coverage_count = 0
            for subset in pool:
                if any(g.isdisjoint(subset) for g in requirements):
                    continue
                coverage_count += 1
                layout = Layout(case, original+subset, max_walk_m)
                if capacity_bound(case.demand, layout.capacity, layout.eligible) < target:
                    continue
                if baseline is None:
                    engine = engine_class(case)
                    baseline = np.zeros((case.population.size,)*2)
                    for seed in seeds:
                        baseline += engine.terminal(original, seed)
                    baseline /= len(seeds)
                ordered.append((subset, layout.proxy(baseline), None))
            ordered.sort(key=lambda pair: (-pair[1], pair[0]))
        elif enumerated:
            ordered = _covered_layouts(pool, original_reach, extra_reach)
        else:
            # Stream exhaustive layouts independently of all screening and ranking.
            ordered = ((subset, None, rank) for rank, subset in enumerate(pool, 1))
        count = 0
        successes = 0
        for subset, score, rank in ordered:
            count += 1
            if engine is None:
                engine = engine_class(case)
            layout = Layout(case, original+subset, max_walk_m)
            runs = []
            for seed in seeds:
                flow = engine.terminal(layout.opened, seed)
                pref = layout.preference(flow)
                run = layout.admit(pref, seed)
                runs.append(asdict(run))
                calls += 1
            passed = all(r["admitted"] == target for r in runs)
            if passed:
                successes += 1
                if minimum is None:
                    minimum = k
                if k == minimum:
                    solutions.append(subset)
                if not screened and first_hit is None:
                    first_hit = {"ordinal": offset+rank, "level_ordinal": rank,
                                 "added": k, "layout": names(subset),
                                 "elapsed_s": perf_counter()-started}
            if include_runs:
                detail = {"added": names(subset), "proxy_admitted": score,
                          "passes": passed, "runs": runs}
                if rank is not None:
                    detail.update(ordinal=offset+rank, level_ordinal=rank)
                evaluated.append(detail)
        if not screened:
            coverage_count = count
        levels.append({"added": k, "layouts": total,
                       "passes": successes, "coverage_excluded": total-coverage_count,
                       "capacity_excluded": coverage_count-count,
                       "simulated": count})
        if solutions and not enumerated:
            break

    status = ("optimal" if solutions else
              "infeasible" if no_route or max_add == len(candidates)
              else "no_solution_through_limit")
    return {"mode": mode, "status": status, "seeds": list(seeds),
            "backend": backend, "numpy_fallbacks": getattr(engine, "fallbacks", 0),
            "max_walk_m": float(max_walk_m), "demand": target,
            "existing": names(original), "candidate_count": len(candidates),
            "through": levels[-1]["added"], "minimum_additions": minimum,
            "solutions": [names(s) for s in sorted(solutions)],
            "disjoint_groups": [names(g) for g in groups] if screened else None,
            "levels": levels, "simulations": calls,
            "enumerated": visited if not screened else None, "first_hit": first_hit,
            "ranking_flows": len(seeds) if baseline is not None else 0,
            "elapsed_s": perf_counter()-started, "evaluated": evaluated}
