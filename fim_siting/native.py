"""Explicit, optional C++17 mobility kernel. Importing never builds or loads code."""
import argparse
import ctypes as ct
from functools import lru_cache
from hashlib import sha256
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

import numpy as np

from .mobility import Mobility

_SOURCE = Path(__file__).with_name("terminal.cpp")
_SHUFFLE = ct.CFUNCTYPE(ct.c_int, ct.POINTER(ct.c_int64), ct.c_size_t)
_DRAW = ct.CFUNCTYPE(ct.c_double, ct.c_void_p)


def library_path():
    identity = sha256(_SOURCE.read_bytes()).hexdigest()[:16]
    suffix = ".dylib" if sys.platform == "darwin" else ".so"
    name = f"fim-{sys.platform}-{platform.machine()}-{identity}{suffix}"
    return _SOURCE.parent / "_build" / name


def build():
    """Compile the adjacent source file only on explicit request."""
    if sys.platform not in ("darwin", "linux"):
        raise OSError("Native build supports macOS and Linux. Use --backend numpy.")
    target = library_path()
    target.parent.mkdir(exist_ok=True)
    shared = "-dynamiclib" if sys.platform == "darwin" else "-shared"
    with tempfile.TemporaryDirectory(dir=target.parent) as temporary:
        library = Path(temporary) / target.name
        subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O3",
                        "-fPIC", "-ffp-contract=off", shared, str(_SOURCE),
                        "-o", str(library)], check=True)
        library.replace(target)
    return target


@lru_cache(maxsize=1)
def _load():
    path = library_path()
    if not path.is_file():
        raise OSError("Missing C++ kernel. Run python -m fim_siting.native --build")
    run = ct.CDLL(str(path)).fim_terminal
    buffer = np.ctypeslib.ndpointer
    floats = buffer(dtype=np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
    indices = buffer(dtype=np.int32, flags=("C_CONTIGUOUS", "ALIGNED"))
    radii = buffer(dtype=np.uint8, flags=("C_CONTIGUOUS", "ALIGNED"))
    run.argtypes = [ct.c_int, ct.c_int, ct.c_size_t, floats, indices, indices,
                    floats, floats, radii, ct.c_void_p, _DRAW, _SHUFFLE, floats]
    run.restype = ct.c_int
    return run


class NativeMobility(Mobility):
    """Share all grid preparation, site scoring and random seeds with Mobility."""

    def __init__(self, case):
        super().__init__(case)
        self._run = _load()
        self.fallbacks = 0
        size = len(self.population)
        if size > np.iinfo(np.int32).max // 50:
            raise ValueError("grid is too large for native indexing")
        self._population = np.ascontiguousarray(self.population, dtype=np.float64)
        self._edges = np.full((size, 8), -1, np.int32)
        self._local = np.full((size, 2, 25), -1, np.int32)
        self._repel = np.zeros((size, 2, 2), np.float64)
        for i, neighbors in self.moves.items():
            self._edges[i] = neighbors
        for (i, radius), cells in self.local.items():
            self._local[i, radius-1, :len(cells)] = cells
            self._repel[i, radius-1] = self.repulsion[i, radius]

    def terminal(self, opened, seed):
        size = self._population.size
        counts = np.bincount(self.case.site_cell[list(opened)], minlength=size)
        scores = np.ascontiguousarray(self.roof * (1 + .1 * counts), dtype=np.float64)
        rng = np.random.default_rng(seed)
        radii = rng.choice((1, 2), self.n, p=(.4, .6)).astype(np.uint8)
        stream = rng.bit_generator.ctypes
        flow = np.zeros((size, size), dtype=np.float64)
        errors = []

        @_SHUFFLE
        def shuffle(ptr, length):
            try:
                view = np.ctypeslib.as_array(ptr, shape=(length,))
                view[:] = rng.permutation(view)
                return 0
            except BaseException as exc:
                # ctypes callbacks must return across the C boundary first.
                errors.append(exc)
                return -1

        status = self._run(size, self.cols, self.n, self._population, self._edges,
                           self._local, self._repel, scores, radii, stream.state,
                           stream.next_double, shuffle, flow)
        if errors:
            raise errors[0]
        if status == 1:
            # A tied target has a per-packet random choice. Restart the full
            # trajectory with the unmodified seed, never a partially used stream.
            self.fallbacks += 1
            return super().terminal(opened, seed)
        if status == -6:
            raise MemoryError("native mobility allocation failed")
        if status:
            raise RuntimeError(f"native mobility failed with status {status}")
        if not np.allclose(flow.sum(axis=1), self.population, atol=1e-6, rtol=0):
            raise ArithmeticError("native grid population was not conserved")
        return flow


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the optional C++17 backend")
    parser.add_argument("--build", action="store_true", required=True)
    parser.parse_args()
    try:
        print(build().name)
    except (OSError, subprocess.CalledProcessError) as error:
        parser.error(str(error))
