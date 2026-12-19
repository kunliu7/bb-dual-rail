"""BB instances and the six full-fold lattice baselines for Fig. 10.

The folding and matching method follows Poole et al., Phys. Rev. A 111,
022433 (2025). Reconstruct from selected exponents without rerunning the search.
"""

import csv
import hashlib
import json
from math import gcd, lcm
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment


def rebuild(code, choices):
    """Fold the two data tori and assign checks for this fixed placement."""
    l, m = int(code["l"]), int(code["m"])
    size = l * m
    a, b, c, d, offset = np.asarray(choices)

    def period(v):
        return lcm(l // gcd(l, v[0]), m // gcd(m, v[1]))

    h, w = period(a), period(b)
    assert h * w == size
    u, v = np.indices((h, w))
    sites = np.stack([u, v], axis=-1).reshape(-1, 2)
    data_xy = np.empty((2 * size, 2), dtype=int)
    grid = np.full((2 * h, 2 * w), "", dtype=f"<U{len(str(size - 1)) + 1}")

    def index(xy):
        return (xy % [l, m]) @ [m, 1]

    def label(kind, number):
        return kind + str(number).zfill(len(str(size - 1)))

    for block, (basis, shift) in enumerate([([a, b], [0, 0]), ([c, d], offset)]):
        ids = index(sites @ basis + shift)
        assert len(set(ids)) == size
        torus = sites * 2 + block
        folded = np.where(torus < [h, w], 2 * torus, 4 * np.array([h, w]) - 1 - 2 * torus)
        data_xy[ids + block * size] = folded
        for xy, number in zip(folded, ids):
            grid[tuple(xy)] = label("LR"[block], number)

    def terms(name):
        return np.array([list(map(int, code[f"{name}{i}"].split(","))) for i in (1, 2, 3)])

    gens_a, gens_b = terms("A"), terms("B")
    origin = np.indices((l, m)).reshape(2, -1).T[:, None, :]
    supports = np.vstack(
        [
            np.hstack([index(origin + left), size + index(origin + right)])
            for left, right in [(-gens_b, -gens_a), (gens_a, gens_b)]
        ]
    )
    empty = np.argwhere(grid == "")
    delta = data_xy[supports][:, None, :, :] - empty[None, :, None, :]
    squared = np.sum(delta**2, axis=-1)
    worst = squared.max(axis=2)
    # Smallest squared distance bound allowing all checks to be placed.
    bounds = np.unique(worst)
    lo, hi = -1, len(bounds) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        forbidden = (worst > bounds[mid]).astype(int)
        if forbidden[linear_sum_assignment(forbidden)].sum():
            lo = mid
        else:
            hi = mid
    limit = bounds[hi]
    # Among permitted assignments, maximize the sum of inverse sixth powers.
    scores = np.power(squared.astype(float), -3).sum(axis=2)
    scores[worst > limit] = -np.inf
    checks, columns = linear_sum_assignment(scores, maximize=True)
    for check, xy in zip(checks, empty[columns]):
        grid[tuple(xy)] = label("ZX"[check // size], check % size)
    assert len(set(grid.flat)) == grid.size
    return grid, limit


DATA = Path(__file__).with_name("data")


def code_rows():
    with (DATA / "BB_codes.csv").open() as stream:
        return {int(row["n"]): row for row in csv.DictReader(stream, delimiter="|")}


def lattice_grid(n):
    rows = json.loads((DATA / "fig10-bases.json").read_text())
    for row in rows:
        if n == row["n"]:
            grid, limit = rebuild(code_rows()[n], row["options"])
            raw = json.dumps(grid.tolist(), separators=(",", ":")).encode()
            if hashlib.sha256(raw).hexdigest() != row["grid_sha256"] or limit != row["max_distance_squared"]:
                raise ValueError(f"Fig. 10 grid differs at n={n}. Check the NumPy and SciPy versions.")
            return grid
    raise ValueError(f"No Fig. 10 lattice parameters for n={n}")
