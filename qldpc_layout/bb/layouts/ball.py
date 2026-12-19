from copy import deepcopy
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ...code import BBCode
from ...combinatorial import Monomial, find_monomial_pairs, solve_mixed_field_system
from ...commons import GridQubit
from .base_bb_layout import BaseBBLayout


@dataclass
class BallSearchResult:
    is_valid: bool
    g: tuple[int, int]
    h: tuple[int, int]
    mu: int
    lamb: int
    l_checks: list[tuple[int, int]]
    l_rel_coords: list[tuple[int, int]]
    r_checks: list[tuple[int, int]]
    r_rel_coords: list[tuple[int, int]]
    check_center: tuple[int, int]
    LR: tuple[int, int]

    def __str__(self) -> str:
        s = f"{'Valid' if self.is_valid else 'Invalid'}\n"
        s += f"g = {self.g}, h = {self.h}\n"
        s += f"mu = {self.mu}, lamb = {self.lamb}\n"
        for check, rel_coords in zip(self.l_checks, self.l_rel_coords):
            s += f"l_rel_coord = {rel_coords}, exp = {check}\n"
        for check, rel_coords in zip(self.r_checks, self.r_rel_coords):
            s += f"r_rel_coord = {rel_coords}, exp = {check}\n"
        s += f"check_center = {self.check_center}\n"
        s += f"LR = {self.LR}\n"
        return s


class BallLayout(BaseBBLayout):
    """Search for a translation-invariant BB layout on a torus."""

    def __init__(self, code: BBCode) -> None:
        self.code = code
        self.four_qubit_cell = [["L", "X"], ["Z", "R"]]

    def build(self, find_one: bool = False, *, selection: str = "minimax") -> np.ndarray:
        """Choose a candidate at the first feasible radius.

        Use minimax for geometry and memory circuits. Fig. 10 timings
        used the last candidate in enumeration order.
        """
        if selection not in ("minimax", "last") or (find_one and selection == "last"):
            raise ValueError("Use minimax or last. find_one is incompatible with last.")

        basis_cands = find_monomial_pairs(self.code.l, self.code.m)
        LR_cands = [(i, j) for j in range(self.code.m) for i in range(self.code.l)]
        max_radius = max(self.code.l, self.code.m)
        rsts: list[tuple[BallSearchResult, BallSearchResult]] = []

        # NOTE: get the monomials of the X / Z checks assuming L = 1 and R = 1
        lx_checks, rx_checks = self.get_check_qubits("X")
        lz_checks, rz_checks = self.get_check_qubits("Z")

        radius = 0
        for r in range(2, max_radius + 1):
            rel_coord_cands = l1_norm_coordinates(r)
            x_rsts = find_valid_rel_coords_for_all_some_type_of_check(
                lx_checks, rx_checks, LR_cands, basis_cands, rel_coord_cands, self.code.l, self.code.m, r, False
            )

            for x_rst in x_rsts:
                if not x_rst.is_valid:
                    continue

                z_basis = [(x_rst.g, x_rst.h, x_rst.mu, x_rst.lamb)]
                z_rsts = find_valid_rel_coords_for_all_some_type_of_check(
                    lz_checks,
                    rz_checks,
                    [x_rst.LR],
                    z_basis,
                    rel_coord_cands,
                    self.code.l,
                    self.code.m,
                    r,
                    False,
                )

                for z_rst in z_rsts:
                    if z_rst.is_valid:
                        rsts.append((x_rst, z_rst))

            if rsts:
                radius = r
                # The two paper conventions use this first feasible radius.
                break

        if not rsts:
            raise ValueError("No feasible layout found")
        if selection == "last":
            rsts = [rsts[-1]]
        elif find_one:
            rsts = [rsts[0]]

        min_max_d = float("inf")
        for rst in rsts:
            grid = self.gen_layout(*rst)
            self.grid = grid
            self.is_built = True
            self._set_qubit_to_coord_map()
            max_d = self.check_invariant_structure_and_max_toric_distance(1, radius)
            if min_max_d > max_d:
                min_max_d = max_d
                best_rst = rst

        grid = self.gen_layout(*best_rst)
        self.grid = grid
        self.is_built = True
        self._set_qubit_to_coord_map()

        return grid

    def gen_layout(self, x_rst: BallSearchResult, z_rst: BallSearchResult) -> NDArray:
        # grid = np.empty((2*self.code.l, 2*self.code.m), dtype=GridQubit)
        assert x_rst.mu == z_rst.mu
        assert x_rst.lamb == z_rst.lamb

        mu = x_rst.mu
        lamb = x_rst.lamb

        grid = np.empty((2 * mu, 2 * lamb), dtype=object)
        g_l = x_rst.g
        h_l = x_rst.h
        assert x_rst.g == z_rst.g
        assert x_rst.h == z_rst.h

        LR = z_rst.LR

        basis_dict = {"L": (g_l, h_l), "X": (g_l, h_l), "Z": (g_l, h_l), "R": (g_l, h_l)}

        centers_dict = {"L": (0, 0), "X": x_rst.check_center, "Z": z_rst.check_center, "R": LR}

        grid = np.empty((2 * mu, 2 * lamb), dtype=object)
        for i in range(2):
            for j in range(2):
                qtype = self.four_qubit_cell[i][j]
                basis = basis_dict[qtype]
                subgrid = self.gen_layout_for_one_type(centers_dict[qtype], basis[0], basis[1], mu, lamb, qtype)
                grid[i::2, j::2] = subgrid

        return grid

    def gen_layout_for_one_type(
        self, center: tuple[int, int], g: tuple[int, int], h: tuple[int, int], mu: int, lamb: int, qtype: str
    ) -> NDArray:
        grid = np.empty((mu, lamb), dtype=object)
        grid[0, 0] = GridQubit(qtype, self.code.monomial_to_qid(*center))
        for a in range(mu):
            for b in range(lamb):
                mono = (Monomial(*center) * (Monomial(*g) ** a) * (Monomial(*h) ** b)) % (
                    self.code.l,
                    self.code.m,
                )
                exps = mono.as_tuple()
                qid = self.code.monomial_to_qid(*exps)
                grid[a, b] = GridQubit(qtype, qid)

        return grid

    def get_check_qubits(self, check_qubit_type: str) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
        """Assume the data qubit has monomial 1, (qid=0), derive the monomials of the X / Z checks"""
        l_check_qids = self.code.get_interacting_qids(0, "L", check_qubit_type)
        l_checks = [self.code.qid_to_monomial(qid) for qid in l_check_qids]

        r_check_qids = self.code.get_interacting_qids(0, "R", check_qubit_type)
        r_checks = [self.code.qid_to_monomial(qid) for qid in r_check_qids]

        return l_checks, r_checks


def l1_norm_coordinates(r: int) -> list[tuple[int, int]]:
    """Get all relative coordinates that are within distance r from the center cell."""
    coordinates = []
    for a in range(-r, r + 1):
        b = r - abs(a)
        coordinates.append((a, b))
        if b != 0:
            coordinates.append((a, -b))
    return coordinates


def to_shorter_coord(a: int, b: int, mu: int, lamb: int) -> tuple[int, int]:
    """Convert a coordinate (a, b) to a shorter coordinate (a', b')"""
    a %= mu
    b %= lamb
    if a > mu // 2:
        a -= mu
    if b > lamb // 2:
        b -= lamb
    return a, b


def find_valid_rel_coords_for_all_some_type_of_check(
    lx_checks: list[tuple[int, int]],
    rx_checks: list[tuple[int, int]],
    LR_cands: list[tuple[int, int]],
    basis_cands: list[tuple[tuple[int, int], tuple[int, int], int, int]],
    rel_coord_cands: list[tuple[int, int]],
    l: int,
    m: int,
    r: int,
    find_one: bool = True,
) -> list[BallSearchResult]:
    """1. Place L at the center cell of the circle.
    2. For each X check, find a relative coordinate that is within distance r from the center cell.
    3. Iterate all LR, and settle down the monomial of R as LR in the center cell.
    4. Adjust `rx_checks` since we change R in the center cell from 1 to LR.
    5. For each X check, verify if range of X-R is within distance r.
    6. What returns is a list of valid solutions which guarantee that all X checks are within distance r for both L and R.

    Args:
        lx_checks (list[tuple[int, int]]): The monomials of the X checks to be placed, assuming L = 1
        rx_checks (list[tuple[int, int]]): The monomials of the X checks to be placed, assuming R = 1
        LR_cands (list[tuple[int, int]]): The relative coordinates of L and R in the center cell
    """
    rsts: list[BallSearchResult] = []
    for g_x, h_x, mu_x, lamb_x in basis_cands:
        # NOTE: first, see if we can place L at the center cell of the circle, and X checks that act on this L qubit
        # can be placed within distance r of the center cell.
        lx_rsts = find_valid_rel_coords(lx_checks, rel_coord_cands, g_x, h_x, mu_x, lamb_x, l, m, r)
        if not lx_rsts:
            continue

        for lx_rst in lx_rsts:
            x_center = lx_rst.check_center
            for LR in LR_cands:
                # NOTE: in the center cell, L * LR = R. The input `lx_checks` and `rx_checks` are both relative to L = 1 and R = 1.
                # So, we need to convert them to relative to L * LR = R.
                rx_checks_centered = [(Monomial(*r2x) * Monomial(*LR) % (l, m)).as_tuple() for r2x in rx_checks]
                is_all_in_ball = True
                rel_coords: list[tuple[int, int]] = []
                for rx_check in rx_checks_centered:
                    rel_coord = get_rel_coord(x_center, rx_check, g_x, h_x, mu_x, lamb_x, l, m)
                    l1_norm = np.linalg.norm(rel_coord, ord=1)
                    if l1_norm > r:
                        is_all_in_ball = False
                        break
                    rel_coords.append(rel_coord)

                if is_all_in_ball:
                    # valid basis
                    x_rst = deepcopy(lx_rst)
                    x_rst.r_checks = rx_checks
                    x_rst.r_rel_coords = rel_coords
                    x_rst.LR = LR
                    x_rst.is_valid = True
                    rsts.append(x_rst)

                if rsts and find_one:
                    return rsts
    return rsts


def find_valid_rel_coords(
    checks: list[tuple[int, int]],
    rel_coord_candidates: list[tuple[int, int]],
    g: tuple[int, int],
    h: tuple[int, int],
    mu: int,
    lamb: int,
    l: int,
    m: int,
    r: int,
    find_one: bool = True,
) -> list[BallSearchResult]:
    """1. Place checks[0] at one of the relative coordinates in rel_coord_candidates.
    2. Derive the monomial of the check in the center of the circle. The L/R qubit in this center cell is what `checks` acts on.
    3. For each check in checks[1:], find a relative coordinate that is within distance r from the previous check.
    4. If all checks are within distance r, return the result.

    Args:
        checks (list[tuple[int, int]]): The monomials of the checks to be placed
        rel_coord_candidates (list[tuple[int, int]]): The relative coordinates to be considered for the first check
    """
    rsts = []
    for first_rel_coord in rel_coord_candidates:
        # NOTE: center * g^a h^b = checks[0], where first_rel_coord is (a, b)
        diff = (Monomial(*g) ** first_rel_coord[0]) * (Monomial(*h) ** first_rel_coord[1])
        # If we place the first check at first_rel_coord, the monomial of the check in the center of the circle is:
        check_center = Monomial(*checks[0]) / diff
        check_center %= (l, m)

        rel_coords = [first_rel_coord]
        for check in checks[1:]:
            rel_coord = get_rel_coord(check_center.as_tuple(), check, g, h, mu, lamb, l, m)
            l1_norm = np.linalg.norm(rel_coord, ord=1)
            if l1_norm > r:
                break

            rel_coords.append(rel_coord)

        if len(rel_coords) == len(checks):
            rst = BallSearchResult(
                True, g, h, mu, lamb, checks, rel_coords, [], [], check_center.as_tuple(), (0, 0)
            )
            rsts.append(rst)
            if find_one:
                break

    return rsts


def get_rel_coord(
    src: tuple[int, int],
    dst: tuple[int, int],
    g: tuple[int, int],
    h: tuple[int, int],
    mu: int,
    lamb: int,
    l: int,
    m: int,
) -> tuple[int, int]:
    """Given a pair of monomials, find a relative coordinate that satisfies the equation:
    src * g^a h^b = dst, where (a, b) is the relative coordinate.
    """
    src_to_dst = Monomial(*dst) / Monomial(*src)
    src_to_dst %= (l, m)
    sols = solve_mixed_field_system(g[0], h[0], src_to_dst.xexp, l, mu, g[1], h[1], src_to_dst.yexp, m, lamb)
    assert len(sols) == 1, "Must only have one solution"
    sol = sols[0]
    _dst = Monomial(*src) * (Monomial(*g) ** sol[0]) * (Monomial(*h) ** sol[1]) % (l, m)
    assert _dst == Monomial(*dst)

    sol = to_shorter_coord(sol[0], sol[1], mu, lamb)
    assert Monomial(*src) * Monomial(*g) ** sol[0] * Monomial(*h) ** sol[1] % (l, m) == Monomial(*dst) % (l, m)
    return sol
