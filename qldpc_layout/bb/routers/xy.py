from typing import override

from ...action import Action
from ...commons import group_actions_by_greedy
from ..layouts.base_bb_layout import BaseBBLayout
from .base_bb_router import BaseBBRouter, Coord, CXType


class XYRouter(BaseBBRouter):
    def __init__(self, layout: BaseBBLayout, **kwargs):
        super().__init__(layout, **kwargs)

    @override
    def get_moves(self, act: Action, cur_coord: Coord) -> list[list[str]]:
        phase_moves = []
        for axis in [1, 0]:
            moves = self.get_moves_directly(cur_coord, act.dst_coord, axis)
            phase_moves.append(moves)
        return phase_moves

    @override
    def decompose(
        self, cx_types: list[CXType], last_round_acts: list[Action] | None = None
    ) -> list[list[Action]]:
        acts_lst = []
        for cx_type in cx_types:
            acts = self.get_original_actions(cx_type.src_qtype, cx_type.dst_qtype, cx_type.matrix_i)
            acts_lst.append(acts)
        return group_actions_by_greedy(acts_lst, self.are_two_groups_conflict_free, True, last_round_acts)

    @override
    def parallel_moves_fn(
        self,
        acts: list[Action],
        cur_coords: list[Coord],
        phase_to_act_to_moves: list[list[list[str]]],
        reverse: bool = False,
    ) -> list[Coord]:
        return self.parallel_moves_with_swaps(acts, cur_coords, phase_to_act_to_moves, reverse)
