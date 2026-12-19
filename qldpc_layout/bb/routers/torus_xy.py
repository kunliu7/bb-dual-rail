from typing import override

from ...action import Action
from ...commons import group_actions_by_greedy
from ...commons.base_router import CXType
from ..layouts.base_bb_layout import BaseBBLayout
from .base_bb_router import BaseBBRouter, Coord


class TorusXYRouter(BaseBBRouter):
    def __init__(self, layout: BaseBBLayout, **kwargs):
        super().__init__(layout, **kwargs)

    @override
    def get_moves(self, act: Action, cur_coord: Coord) -> list[list[str]]:
        phase_moves = []
        for axis in [1, 0]:
            moves = self._get_moves_toricly(cur_coord, act.dst_coord, axis)
            phase_moves.append(moves)
        return phase_moves

    def _get_moves_toricly(self, src_coord: Coord, dst_coord: Coord, axis: int) -> list[str]:
        shift = BaseBBLayout.shortest_shift(src_coord[axis], dst_coord[axis], self.layout.grid.shape[axis])
        if src_coord[axis] == dst_coord[axis]:
            return []
        if axis == 0:
            if shift > 0:
                return ["D"] * shift
            else:
                return ["U"] * (-shift)
        else:
            if shift > 0:
                return ["R"] * shift
            else:
                return ["L"] * (-shift)

    @override
    def next_coord(self, coord: Coord, direction: str) -> Coord:
        if direction == "U":
            dst = (coord[0] - 1, coord[1])
        elif direction == "D":
            dst = (coord[0] + 1, coord[1])
        elif direction == "L":
            dst = (coord[0], coord[1] - 1)
        elif direction == "R":
            dst = (coord[0], coord[1] + 1)
        elif direction == "":
            dst = coord
        else:
            raise ValueError("Invalid direction")
        toric_dst = (dst[0] % self.layout.grid.shape[0], dst[1] % self.layout.grid.shape[1])
        assert toric_dst[0] >= 0 and toric_dst[1] >= 0, f"toric_dst={toric_dst} is out of bounds"
        assert toric_dst[0] < self.layout.grid.shape[0] and toric_dst[1] < self.layout.grid.shape[1], (
            f"toric_dst={toric_dst} is out of bounds"
        )
        return toric_dst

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

    def get_boundary_type(self, act: Action) -> list[str]:
        """Get the boundary types that an action crosses on the torus.

        Returns:
            list[str]: List of boundary types crossed. Possible values:
                - "T": Top boundary
                - "B": Bottom boundary
                - "L": Left boundary
                - "R": Right boundary
        """
        act_types: list[str] = []
        for axis in [1, 0]:  # horizontal (1) first, then vertical (0)
            direct_moves = self.get_moves_directly(act.src_coord, act.dst_coord, axis)
            toric_moves = self._get_moves_toricly(act.src_coord, act.dst_coord, axis)
            if len(direct_moves) == 0:
                act_types.append("I")
                continue
            direct_move = direct_moves[0]
            toric_move = toric_moves[0]

            if toric_move == direct_move:
                act_types.append("I")
                continue

            # If toric moves are different from direct moves, we crossed a boundary
            act_types.append(toric_move)

        return act_types

    def get_boundary_stats(self, acts: list[Action]) -> dict[tuple[str, str, int], list[Action]]:
        """Get statistics about boundary crossings for a list of actions.

        Args:
            acts: List of actions to analyze

        Returns:
            dict[tuple[str, str, int], list[Action]]: Dictionary with counts for each boundary type
        """
        # stats = {"U": 0, "D": 0, "L": 0, "R": 0, "I": 0}
        stats: dict[tuple[str, str, int], list[Action]] = {}

        for act in acts:
            act_types = self.get_boundary_type(act)
            moves = self.get_moves(act, act.src_coord)
            n_moves = sum(len(_phase_moves) for _phase_moves in moves)
            key: tuple[str, str, int] = (act_types[0], act_types[1], n_moves)
            stats[key] = stats.get(key, []) + [act]

        assert sum(len(v) for v in stats.values()) == len(acts)
        return stats
