import numpy as np
from numpy.typing import NDArray

from ...code import BBCode
from ...commons import GridQubit
from ...tables import lattice_grid
from .base_bb_layout import BaseBBLayout


class BipartiteMatchingLayout(BaseBBLayout):
    def __init__(
        self,
        code: BBCode,
        keep_cell_pattern: bool = False,
        label_grid: NDArray[np.str_] | None = None,
    ) -> None:
        """Rebuild the full-fold Fig. 10 baseline or use an explicit label grid."""
        super().__init__(code)
        self.label_grid = label_grid
        self.keep_cell_pattern = keep_cell_pattern

    def build(self) -> np.ndarray:
        if self.label_grid is None:
            self.label_grid = lattice_grid(self.code.n)

        assert isinstance(self.label_grid, np.ndarray)
        n_rows, n_cols = self.label_grid.shape
        self.grid = np.empty((n_rows, n_cols), dtype=object)

        for row in range(n_rows):
            for col in range(n_cols):
                label: str = self.label_grid[row, col]
                qtype = label[0]
                qid = int(label[1:])
                self.grid[row, col] = GridQubit(qtype, qid)

        if self.keep_cell_pattern:
            for row in range(0, n_rows, 4):
                self.grid[[row, row + 1], :] = self.grid[[row + 1, row], :]
            for col in range(0, n_cols, 4):
                self.grid[:, [col, col + 1]] = self.grid[:, [col + 1, col]]
            self.check_invariant_cell_structure()
        self.set_cell(self.grid[:2, :2])
        self.is_built = True
        self._set_qubit_to_coord_map()
        return self.grid

    def set_cell(self, cell: np.ndarray):
        self.four_qubit_cell = [["" for _ in range(2)] for _ in range(2)]
        for i in range(2):
            for j in range(2):
                self.four_qubit_cell[i][j] = cell[i, j].qubit_type
