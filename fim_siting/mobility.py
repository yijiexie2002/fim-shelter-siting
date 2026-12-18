"""Grid mobility reconstructed from the study rules, with explicit random draws."""
from dataclasses import dataclass
from math import atan2, floor, pi, sqrt

import numpy as np

from .case import Case


DIRECTIONS = ((0, 1), (1, 1), (1, 0), (1, -1),
              (0, -1), (-1, -1), (-1, 0), (-1, 1))
EPS = 1e-8


def _angles(x, y):
    if sqrt(x*x + y*y) <= EPS:
        return tuple((i, 0.125) for i in range(8))
    u = (atan2(x, y) % (2*pi)) / (pi/4)
    left = floor(u)
    f = u - left
    if f < 1e-12:
        return ((left % 8, 1.),)
    if 1-f < 1e-12:
        return (((left+1) % 8, 1.),)
    return ((left % 8, 1-f), ((left+1) % 8, f))


def _sample(pairs, uniform):
    # Consume a uniform variate even if there is only one option.
    if len(pairs) == 1:
        return pairs[0][0]
    total = sum(w for _, w in pairs)
    cumulative = []
    t = 0.
    for _, w in pairs:
        t += w / total
        cumulative.append(t)
    for (index, _), end in zip(pairs, cumulative):
        if uniform < end / t:
            return index
    return pairs[-1][0]


@dataclass(slots=True)
class Packet:
    start: int
    cell: int
    radius: int
    mass: float
    path: list[int]
    previous: int = -1
    stopped: bool = False


class Mobility:
    """Cache geometry only. Every call recomputes the layout-dependent flow."""

    def __init__(self, case: Case):
        self.case = case
        self.population = case.population.ravel().tolist()
        self.limit = max(self.population)
        self.n = int(np.ceil(case.population / 100.).sum())
        known = case.domain & ~case.unknown
        self.roof = np.where(known & ~case.uninhabited, case.roof, 0.).ravel()
        self.moves, self.local, self.repulsion = {}, {}, {}
        rows, cols = case.domain.shape
        self.cols = cols
        repellers = (case.hazard | case.uninhabited).ravel()
        for a in map(int, np.flatnonzero(case.domain)):
            i, j = divmod(a, cols)
            moves = []
            for k, (di, dj) in enumerate(DIRECTIONS):
                u, v = i + di, j + dj
                ok = (0 <= u < rows and 0 <= v < cols and known[u, v]
                      and case.transitions[i, j, k])
                moves.append(u*cols+v if ok else -1)
            self.moves[a] = moves
            for r in (1, 2):
                cells = [u*cols+v for u in range(max(0, i-r), min(rows, i+r+1))
                         for v in range(max(0, j-r), min(cols, j+r+1))
                         if case.domain[u, v]]
                self.local[a, r] = cells
                diff = [(i-b//cols, j-b%cols) for b in cells if b != a and repellers[b]]
                delta = np.asarray(diff, float).reshape(-1, 2)
                force = (delta / (delta**2).sum(axis=1, keepdims=True)).sum(axis=0)
                self.repulsion[a, r] = tuple(map(float, force))

    def _targets(self, key, scores, available):
        a, _ = key
        cells = [b for b in self.local[key] if scores[b] > 0
                 and (a == b or available[b] > EPS)]
        if not cells:
            return [-1]
        best = max(scores[b] for b in cells)
        i, j = divmod(a, self.cols)
        distances = {b: (i-b//self.cols)**2 + (j-b%self.cols)**2
                     for b in cells if best-scores[b] <= 1e-12}
        closest = min(distances.values())
        return [b for b, d in distances.items() if d == closest]

    def _force(self, key, target):
        x, y = self.repulsion[key]
        a, _ = key
        if target != -1 and target != a:
            di = target//self.cols - a//self.cols
            dj = target % self.cols - a % self.cols
            distance = sqrt(di*di + dj*dj)
            x += di / distance
            y += dj / distance
        return x, y, _angles(x, y)

    def terminal(self, opened, seed):
        """Origin-cell by final-cell weighted counts. No admission is implied."""
        size = len(self.population)
        counts = np.bincount(self.case.site_cell[list(opened)], minlength=size)
        scores = (self.roof * (1 + .1 * counts)).tolist()
        occ = self.population.copy()
        rng = np.random.default_rng(seed)
        radii = rng.choice((1, 2), self.n, p=(.4, .6))
        packets = []
        for a, people in enumerate(occ):
            while people > 0:
                mass = min(100., people)
                packets.append(Packet(a, a, int(radii[len(packets)]), mass, [a]))
                people -= mass
        for _ in range(600):
            active = [i for i, p in enumerate(packets) if not p.stopped]
            if not active:
                break
            free = [self.limit-value for value in occ]
            options, base, chosen, sums = {}, {}, {}, {}
            for i in active:
                p = packets[i]
                a = p.cell
                key = a, p.radius
                if key not in options:
                    options[key] = self._targets(key, scores, free)
                choices = options[key]
                dest = choices[0] if len(choices) == 1 else choices[rng.integers(len(choices))]
                token = key, dest
                chosen[i] = token
                if token not in base:
                    base[token] = self._force(key, dest)
                vector = sums.setdefault(a, [0., 0., 0.])
                vector[2] += p.mass
                if dest != a:
                    k = _sample(base[token][2], rng.random())
                    di, dj = DIRECTIONS[k]
                    vector[0] += p.mass * di
                    vector[1] += p.mass * dj
            # Each occupied cell casts one unit vote if its net direction is nonzero.
            votes = {}
            for a, (x, y, mass) in sums.items():
                x, y = x / mass, y / mass
                length = sqrt(x*x + y*y)
                if length > EPS:
                    votes[a] = (x / length, y / length)
            headings = {}
            for token, (x, y, _) in base.items():
                dx = dy = 0.
                for neighbour in self.local[token[0]]:
                    if neighbour in votes:
                        u, v = votes[neighbour]
                        dx += u
                        dy += v
                headings[token] = _angles(x+dx, y+dy)

            for i in rng.permutation(active):
                p = packets[i]
                a = p.cell
                token = chosen[i]
                target = token[1]
                if a == target or p.path.count(a) > 3:
                    p.stopped = True
                    continue
                rng.random()  # Preserve the exploration draw at probability zero.
                moves = self.moves[a]
                valid = [(b, w) for k, w in headings[token]
                         if (b := moves[k]) >= 0 and b != p.previous
                         and self.limit-occ[b] > EPS]
                if not valid:
                    valid = [(b, 1.) for b in moves if b >= 0 and self.limit-occ[b] > EPS]
                if not valid:
                    p.path.append(a)
                    p.stopped = p.path.count(a) > 3
                    continue
                b = _sample(valid, rng.random())
                amount = min(p.mass, self.limit-occ[b])
                if amount < p.mass-EPS:
                    packets.append(Packet(p.start, a, p.radius, p.mass-amount,
                                          p.path+[a], p.previous))
                    p.mass = amount
                occ[a] -= amount
                occ[b] += amount
                p.previous, p.cell = a, b
                p.path.append(b)
                p.stopped = b == target
            if min(occ) < -EPS or max(occ) > self.limit+EPS:
                raise ArithmeticError("grid occupancy out of bounds")
        if any(not p.stopped for p in packets):
            raise RuntimeError("mobility did not settle within 600 iterations")
        flow = np.zeros((size, size))
        for p in packets:
            flow[p.start, p.cell] += p.mass
        if not np.allclose(flow.sum(axis=1), self.population, atol=1e-6, rtol=0):
            raise ArithmeticError("grid population was not conserved")
        return flow
