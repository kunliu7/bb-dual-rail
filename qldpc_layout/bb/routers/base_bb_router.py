from typing import Callable, override

import numpy as np
from matplotlib.axes import Axes

from ...action import Action
from ...commons.base_router import (
    BaseRouter,
    Coord,
    CXType,
    OnePassResult,
    SyndromeExtractionResult,
)
from ..layouts.base_bb_layout import BaseBBLayout


class BaseBBRouter(BaseRouter):
    def __init__(self, layout: BaseBBLayout, **kwargs) -> None:
        super().__init__(**kwargs)
        self.layout = layout
        self.code = layout.code
        self.grid = layout.grid
        self.kwargs = kwargs
        self.figs: list[tuple[Callable[[Axes, bool, bool, bool], None], str]] = []
        self.snaps: list[tuple[np.ndarray, list[Action], list[Coord]]] = []

    def are_srq_and_dst_at_same_axis(self, src_qtype: str, dst_qtype: str, axis: int) -> bool:
        src_coord = self.get_coord_in_cell_by_qtype(src_qtype)
        dst_coord = self.get_coord_in_cell_by_qtype(dst_qtype)
        return src_coord[axis] == dst_coord[axis]

    def get_coord_in_cell_by_qtype(self, qtype: str) -> tuple[int, int]:
        cell = np.array(self.layout.four_qubit_cell)
        rst = np.where(cell == qtype)
        return rst[0][0], rst[1][0]

    @staticmethod
    def get_coord_in_cell_by_coord(coord: Coord) -> tuple[int, int]:
        row = coord[0] % 2
        col = coord[1] % 2
        return row, col

    def get_original_actions(self, src_qtype: str, dst_qtype: str, matrix_i: int) -> list[Action]:
        acts = []
        for src_qid in range(self.code.lm):
            dst_qid = self.code.get_interacting_qids(src_qid, src_qtype, dst_qtype, matrix_i)[0]
            src_coord = self.layout.get_coord(src_qtype, src_qid)
            dst_coord = self.layout.get_coord(dst_qtype, dst_qid)
            act = Action(src_qtype, src_qid, src_coord, dst_qtype, dst_qid, dst_coord, -1, -1)
            acts.append(act)
        return acts

    def sim_syndrome_extraction_two_interleaved(self) -> SyndromeExtractionResult:
        """Simulate in the IBM paper circuit, Fig. 5."""
        se_rst = SyndromeExtractionResult()
        for cx_types in self.get_cx_orders_for_two_interleaved():
            op_rst = self.run(cx_types)
            se_rst.add_one_pass_result(op_rst)
        return se_rst

    @staticmethod
    def get_cx_orders_for_two_interleaved() -> list[list[CXType]]:
        """IBM paper, Fig. 5. depth 7."""
        x_chk_to_dst_and_mat_id = [("IDLE", -1), ("L", 2), ("R", 2), ("R", 1), ("R", 3), ("L", 1), ("L", 3)]
        z_chk_to_dst_and_mat_id = [("R", 1), ("R", 3), ("L", 1), ("L", 2), ("L", 3), ("R", 2), ("IDLE", -1)]
        cx_orders: list[list[CXType]] = []
        for pass_i, ((x_dst, x_mat_i), (z_dst, z_mat_i)) in enumerate(
            zip(x_chk_to_dst_and_mat_id, z_chk_to_dst_and_mat_id)
        ):
            if pass_i == 0:
                cx_types = [CXType("Z", z_dst, z_mat_i - 1)]
            elif pass_i == 6:
                cx_types = [CXType("X", x_dst, x_mat_i - 1)]
            else:
                cx_types = [CXType("X", x_dst, x_mat_i - 1), CXType("Z", z_dst, z_mat_i - 1)]
            cx_orders.append(cx_types)
        return cx_orders

    @override
    def run(self, cx_types: list[CXType]) -> OnePassResult:
        round_to_acts = self.decompose(cx_types)
        op_rst = self.run_by_round_acts(round_to_acts)
        return op_rst
