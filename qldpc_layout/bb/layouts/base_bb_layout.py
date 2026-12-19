import itertools
from typing import override

import numpy as np

from ...code import BBCode
from ...commons import BaseLayout, GridQubit


class BaseBBLayout(BaseLayout):
    def __init__(self, code: BBCode) -> None:
        super().__init__()
        self.code = code
        self.four_qubit_cell = [["X", "R"], ["L", "Z"]]
        self._qubit_to_coord: dict[str, np.ndarray] = {}  # [qtype][qid] -> (row, col)

    def comp_coord_smaller_diff(
        self, src_qtype: str, src_qid: int, dst_qtype: str, dst_qid: int, mu: int, lamb: int
    ) -> tuple[int, int]:
        src_coord = self.get_coord(src_qtype, src_qid)
        dst_coord = self.get_coord(dst_qtype, dst_qid)
        #       2}, {dst_coord=} at cell {dst_coord[0] // 2, dst_coord[1] // 2}")
        diff = (
            BaseLayout.shortest_shift(src_coord[0], dst_coord[0], 2 * mu),
            BaseLayout.shortest_shift(src_coord[1], dst_coord[1], 2 * lamb),
        )
        return diff

    @override
    def get_coord(self, qtype: str, qid: int) -> tuple[int, int]:
        assert qtype in ["X", "Z", "L", "R"]
        assert qid < self.code.l * self.code.m
        return self._qubit_to_coord[qtype][qid]

    def get_interacting_qubit_coords(
        self, src_qtype: str, src_qid: int, dst_qtype: str
    ) -> list[tuple[int, int]]:
        qids = self.code.get_interacting_qids(src_qid, src_qtype, dst_qtype)
        return list(self.get_coord(dst_qtype, qid) for qid in qids)

    def _set_qubit_to_coord_map(self) -> None:
        assert self.is_built, "The layout is not built yet."
        self._qubit_to_coord = {}
        for qtype in ["X", "Z", "L", "R"]:
            self._qubit_to_coord[qtype] = np.empty(self.code.l * self.code.m, dtype=tuple)

        for row in range(self.grid.shape[0]):
            for col in range(self.grid.shape[1]):
                qubit = self.grid[row, col]
                qtype = qubit.qubit_type
                self._qubit_to_coord[qtype][qubit.qid] = (row, col)

    def check_invariant_structure_and_max_toric_distance(self, ord: int, r: int | None = None) -> float:
        mu = self.grid.shape[0] // 2
        lamb = self.grid.shape[1] // 2

        max_distance = 0
        action_type_to_max_distance = {}
        for src_qtype in ["X", "Z", "L", "R"]:
            dst_qtypes = ["X", "Z"] if src_qtype in ["L", "R"] else ["L", "R"]
            for dst_qtype in dst_qtypes:
                prev_rel_coords = []
                cur_max_distance = 0
                for qid in range(self.code.l * self.code.m):
                    dst_qids = self.code.get_interacting_qids(qid, src_qtype, dst_qtype)

                    diffs = [
                        self.comp_coord_smaller_diff(src_qtype, qid, dst_qtype, dst_qid, mu, lamb)
                        for dst_qid in dst_qids
                    ]
                    if qid == 0:
                        prev_rel_coords = diffs
                    else:
                        assert np.all([prev_rel_coords[i] == diffs[i] for i in range(len(diffs))]), (
                            f"rel_coords={diffs} != prev_rel_coords={prev_rel_coords}"
                        )

                    l1_ds = np.array([np.linalg.norm(coord, ord=ord) for coord in diffs])
                    cur_max_distance = max(np.max(l1_ds), cur_max_distance)
                if cur_max_distance > max_distance:
                    max_distance = cur_max_distance
                action_type_to_max_distance[(src_qtype, dst_qtype)] = cur_max_distance
                if r is not None:
                    assert max_distance <= 2 * r + 1, f"l1_ds={l1_ds} > 2*r + 1 ={2 * r + 1}"
        return float(max_distance)

    def get_max_direct_distance(self, ord: int) -> float:
        max_d = 0
        for src_qtype, dst_qtype, src_qid in itertools.product(
            ["X", "Z"], ["L", "R"], range(self.code.l * self.code.m)
        ):
            dst_qids = self.code.get_interacting_qids(src_qid, src_qtype, dst_qtype)
            dst_coords: list[tuple[int, int]] = [self.get_coord(dst_qtype, dst_qid) for dst_qid in dst_qids]
            src_coord: tuple[int, int] = self.get_coord(src_qtype, src_qid)
            diffs = [np.array(dst_coord) - np.array(src_coord) for dst_coord in dst_coords]
            l1_ds = np.array([np.linalg.norm(diff, ord=ord) for diff in diffs])
            cur_max_d = np.max(l1_ds)
            if cur_max_d > max_d:
                max_d = cur_max_d
        return float(max_d)

    def get_geometric_dists(self, ord: int, is_torus: bool = False) -> list[float]:
        """Get the geometric distances of the layout for each 2Q gate.

        Args:
            ord (int): The order of the norm.
            is_torus (bool, optional): Whether the distance is computed on a torus. Defaults to False.
        """
        dists = []
        for src_qtype, dst_qtype, src_qid in itertools.product(
            ["X", "Z"], ["L", "R"], range(self.code.l * self.code.m)
        ):
            dst_qids = self.code.get_interacting_qids(src_qid, src_qtype, dst_qtype)
            if is_torus:
                diffs = [
                    self.comp_coord_smaller_diff(
                        src_qtype, src_qid, dst_qtype, dst_qid, self.grid.shape[0] // 2, self.grid.shape[1] // 2
                    )
                    for dst_qid in dst_qids
                ]
            else:
                dst_coords: list[tuple[int, int]] = [self.get_coord(dst_qtype, dst_qid) for dst_qid in dst_qids]
                src_coord: tuple[int, int] = self.get_coord(src_qtype, src_qid)
                diffs = [np.array(dst_coord) - np.array(src_coord) for dst_coord in dst_coords]
            cur_dists = [float(np.linalg.norm(diff, ord=ord)) for diff in diffs]
            dists.extend(cur_dists)
        assert len(dists) == 6 * self.code.n, f"dists={dists} != 6 * {self.code.n} = {6 * self.code.n}"
        return dists

    def get_rel_coord_dict(self) -> dict[tuple[str, str], list[tuple[int, int]]]:
        """Assume that the layout is built and invariant structure is checked.
        Return the relative coordinates from the source qubit to the destination qubit.

        Returns:
            dict[tuple[str, str], list[tuple[int, int]]]: (src_qtype, dst_qtype) -> relative coords,
            e.g. ("X", "Z") -> [(dx, dy), ...], ("Z", "X") -> [(-dx, -dy), ...].
        """
        rel_coord_dict = {}
        for src_qtype in ["X", "Z"]:
            for dst_qtype in ["L", "R"]:
                qid = 0
                dst_qids = self.code.get_interacting_qids(qid, src_qtype, dst_qtype)
                rel_coords = [
                    self.comp_coord_smaller_diff(
                        src_qtype, qid, dst_qtype, dst_qid, self.grid.shape[0] // 2, self.grid.shape[1] // 2
                    )
                    for dst_qid in dst_qids
                ]

                rel_coord_dict[(src_qtype, dst_qtype)] = rel_coords
                rel_coord_dict[(dst_qtype, src_qtype)] = [(-dx, -dy) for dx, dy in rel_coords]

        return rel_coord_dict

    def check_invariant_cell_structure(self):
        cell = self.grid[:2, :2]
        cell_qtypes_pattern = [cell[i, j].qubit_type for i, j in itertools.product(range(2), range(2))]

        for i in range(self.grid.shape[0] // 2):
            for j in range(self.grid.shape[1] // 2):
                cell = self.grid[2 * i : 2 * i + 2, 2 * j : 2 * j + 2]
                cell_qtypes = [cell[i, j].qubit_type for i, j in itertools.product(range(2), range(2))]
                assert np.all(np.array(cell_qtypes) == np.array(cell_qtypes_pattern)), (
                    f"cell_qtypes={cell_qtypes} != cell_qtypes_pattern={cell_qtypes_pattern} "
                    f"at cell coord ({i}, {j})"
                )

    def print_grid(self):
        n_same_type_of_qubits = self.grid.shape[0] * self.grid.shape[1] // 4
        print(f"n_same_type_of_qubits={n_same_type_of_qubits}")
        length_of_str = int(np.ceil(np.log10(n_same_type_of_qubits) - 1) + 1)
        print(f"length_of_str={length_of_str}")
        for row in range(self.grid.shape[0]):
            for col in range(self.grid.shape[1]):
                qubit = self.grid[row, col]
                assert isinstance(qubit, GridQubit), f"qubit={qubit} is not a GridQubit"
                print(f"{qubit.qubit_type}{qubit.qid:0{length_of_str}d}", end=" ")
            print()
        print()
