import numpy as np
from numpy.typing import NDArray

from ...code import BBCode
from ...combinatorial import Monomial
from ...commons import GridQubit
from .base_bb_layout import BaseBBLayout


class GridQubitWithExp(GridQubit):
    def __init__(self, qtype: str, qid: int, xexp: int, yexp: int):
        super().__init__(qtype, qid)
        self.xexp = xexp
        self.yexp = yexp


class NearestNeighborLayout(BaseBBLayout):
    """IBM layout. 4 nearest-neighbor + 2 long-range."""

    def __init__(self, code: BBCode) -> None:
        self.code = code
        # ! This must be co-designed with g_mu_dir_qubit and g_lamb_dir_qubit
        # This one is from IBM Nature paper, Figure 4 B), top-left corner
        self.four_qubit_cell = [["X", "R"], ["L", "Z"]]

        self.bases = get_bases_with_4NN_toric_layout(code.l, code.m, code.a_pows, code.b_pows)

    def get_qubit_type(self, i: int, j: int):
        """Return the type of qubit at position (i, j)"""
        return self.four_qubit_cell[i % 2][j % 2]

    def g_mu_dir_qubit(self, a: int, cur_qid: int, xexp: int, yexp: int) -> tuple[int, int, int]:
        if a % 2 == 0:
            tmp_A = self.code.a[self.i]
            monomial = self.code.a_pows[self.i]
        else:
            tmp_A = self.code.a_inv[self.j]
            monomial = Monomial(*self.code.a_pows[self.j]).T(self.code.l, self.code.m).as_tuple()
            # monomial[0] %= self.code.l
            # monomial[1] %= self.code.m

        new_xexp = (xexp + monomial[0]) % self.code.l
        new_yexp = (yexp + monomial[1]) % self.code.m
        return tmp_A[cur_qid], new_xexp, new_yexp

    def g_lamb_dir_qubit(self, b: int, cur_qid: int, xexp: int, yexp: int) -> tuple[int, int, int]:
        if b % 2 == 0:
            tmp_B = self.code.b[self.g]
            monomial = self.code.b_pows[self.g]
        else:
            tmp_B = self.code.b_inv[self.h]
            monomial = Monomial(*self.code.b_pows[self.h]).T(self.code.l, self.code.m).as_tuple()

        new_xexp = (xexp + monomial[0]) % self.code.l
        new_yexp = (yexp + monomial[1]) % self.code.m
        return tmp_B[cur_qid], new_xexp, new_yexp

    def build(self) -> NDArray:
        """Build the layout"""

        # pairs = find_monomial_pairs(self.code.l, self.code.m)

        # return
        min_max_d = int(1e9)
        best_grid = None
        for basis in self.bases:
            self.g_mu, self.g_lamb, self.mu, self.lamb, self.i, self.j, self.g, self.h = basis
            assert Monomial(*self.g_mu) ** self.mu % (self.code.l, self.code.m) == Monomial(0, 0)
            assert Monomial(*self.g_lamb) ** self.lamb % (self.code.l, self.code.m) == Monomial(0, 0)

            grid = np.empty((2 * self.mu, 2 * self.lamb), dtype=GridQubitWithExp)

            grid[0, 0] = GridQubitWithExp(self.get_qubit_type(0, 0), 0, 0, 0)
            for a in range(2 * self.mu):
                for b in range(2 * self.lamb):
                    cur_qubit = grid[a, b]
                    cur_qid = grid[a, b].qid
                    if a + 1 < 2 * self.mu:
                        bottom_qid, bottom_xexp, bottom_yexp = self.g_mu_dir_qubit(
                            a, cur_qid, cur_qubit.xexp, cur_qubit.yexp
                        )
                        qtype = self.get_qubit_type(a + 1, b)
                        grid[a + 1, b] = GridQubitWithExp(qtype, bottom_qid, bottom_xexp, bottom_yexp)
                    if b + 1 < 2 * self.lamb:
                        right_qid, right_xexp, right_yexp = self.g_lamb_dir_qubit(
                            b, cur_qid, cur_qubit.xexp, cur_qubit.yexp
                        )
                        qtype = self.get_qubit_type(a, b + 1)
                        grid[a, b + 1] = GridQubitWithExp(qtype, right_qid, right_xexp, right_yexp)

            self.grid = grid
            self.is_built = True
            self._set_qubit_to_coord_map()
            cur_max_d = self.check_invariant_structure_and_max_toric_distance(ord=1)
            self._check_qubits_of_same_type(grid, self.g_mu, self.g_lamb, self.mu, self.lamb)
            if cur_max_d < min_max_d:
                min_max_d = cur_max_d
                best_grid = grid
                best_basis = basis

        assert best_grid is not None
        self.g_mu, self.g_lamb, self.mu, self.lamb, self.i, self.j, self.g, self.h = best_basis
        self.grid = best_grid
        self.is_built = True
        self._set_qubit_to_coord_map()
        return grid

    def _check_qubits_of_same_type(self, grid, g_mu, g_lamb, mu, lamb):
        """Check that qubits of the same type are connected correctly according
        to the connection rules.
        """

        for i in range(2):
            for j in range(2):
                subgrid = grid[i::2, j::2]
                to_mu = self.code.xypow(*g_mu)
                to_lamb = self.code.xypow(*g_lamb)
                assert subgrid.shape == (mu, lamb)
                for a in range(mu):
                    for b in range(lamb):
                        cur_qubit = subgrid[a, b]
                        cur_qid = subgrid[a, b].qid
                        if a + 1 < mu:
                            mono = (
                                Monomial(*g_mu)
                                * Monomial(cur_qubit.xexp, cur_qubit.yexp)
                                % (self.code.l, self.code.m)
                            )
                            qid = to_mu[cur_qid]
                            qubit = subgrid[a + 1, b]
                            assert mono.as_tuple() == (qubit.xexp, qubit.yexp), (
                                f"{mono} != {qubit.xexp, qubit.yexp}"
                            )
                            assert qubit.qid == qid
                            assert qubit.xexp == (cur_qubit.xexp + g_mu[0]) % self.code.l
                            assert qubit.yexp == (cur_qubit.yexp + g_mu[1]) % self.code.m

                        if b + 1 < lamb:
                            qid = to_lamb[cur_qid]
                            qubit = subgrid[a, b + 1]
                            assert qubit.qid == qid
                            assert qubit.xexp == (cur_qubit.xexp + g_lamb[0]) % self.code.l
                            assert qubit.yexp == (cur_qubit.yexp + g_lamb[1]) % self.code.m


def get_bases_with_4NN_toric_layout(
    l: int, m: int, a_pows: list[tuple[int, int]], b_pows: list[tuple[int, int]]
) -> list[tuple[tuple[int, int], tuple[int, int], int, int, int, int, int, int]]:
    pairs = []
    lm = l * m

    half_weight = len(a_pows)
    AAinv_id_pairs = [(i, j) for i in range(half_weight) for j in range(half_weight) if i != j]
    BBinv_id_pairs = [(i, j) for i in range(half_weight) for j in range(half_weight) if i != j]

    AAinv_monos = [(Monomial(*a_pows[i]) * Monomial(*a_pows[j]).T(l, m)).as_tuple() for i, j in AAinv_id_pairs]
    BBinv_monos = [(Monomial(*b_pows[i]) * Monomial(*b_pows[j]).T(l, m)).as_tuple() for i, j in BBinv_id_pairs]

    for p, AAinv in enumerate(AAinv_monos):
        asum = np.array(AAinv)
        aset = {(0, 0)}

        while tuple(asum) != (0, 0):
            aset.add(tuple(asum))
            asum += np.array(AAinv)
            asum[0] %= l
            asum[1] %= m

        mu = len(aset)

        if lm % mu != 0:
            # no way to satisfy the lemma
            continue

        for q, BBinv in enumerate(BBinv_monos):
            bsum = np.array(BBinv)
            bset = {(0, 0)}

            while tuple(bsum) != (0, 0):
                bset.add(tuple(bsum))
                bsum += np.array(BBinv)
                bsum[0] %= l
                bsum[1] %= m

            lamb = len(bset)

            if mu * lamb == lm and len(aset.intersection(bset)) == 1:
                i, j = AAinv_id_pairs[p]
                g, h = BBinv_id_pairs[q]
                pairs.append((AAinv, BBinv, mu, lamb, i, j, g, h))

    return pairs
