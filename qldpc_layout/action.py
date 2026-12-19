from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Self


@dataclass
class Action:
    src_qtype: str
    src_qid: Any
    src_coord: tuple[int, int]
    dst_qtype: str
    dst_qid: Any
    dst_coord: tuple[int, int]
    dist: int
    dur: int
    type: str = ""

    def rel_coord(self) -> tuple[int, int]:
        return self.dst_coord[0] - self.src_coord[0], self.dst_coord[1] - self.src_coord[1]

    def reorder(self, axis: int) -> "Action":
        """Keep the higher coordinate (smaller axis-0 element) as the source."""
        if self.rel_coord()[axis] < 0:
            return self.reverse()

        return deepcopy(self)

    def reverse(self) -> "Action":
        return Action(
            self.dst_qtype,
            self.dst_qid,
            self.dst_coord,
            self.src_qtype,
            self.src_qid,
            self.src_coord,
            self.dist,
            self.dur,
            self.type,
        )

    def is_conflict_free_with(self, other: Self, axis: int) -> bool:
        assert axis in [0, 1]
        self_endpts = sorted([self.src_coord[axis], self.dst_coord[axis]])
        other_endpts = sorted([other.src_coord[axis], other.dst_coord[axis]])

        condition1 = self_endpts[0] + 2 <= other_endpts[0] and self_endpts[1] + 2 <= other_endpts[1]
        condition2 = other_endpts[0] + 2 <= self_endpts[0] and other_endpts[1] + 2 <= self_endpts[1]
        return condition1 or condition2

    def get_src_cell_coord(self) -> tuple[int, int]:
        return self.src_coord[0] // 2, self.src_coord[1] // 2

    def get_cell_coord(self, is_src: bool) -> tuple[int, int]:
        if is_src:
            return self.src_coord[0] // 2, self.src_coord[1] // 2
        else:
            return self.dst_coord[0] // 2, self.dst_coord[1] // 2

    def slope(self) -> float:
        rel_coord = self.rel_coord()
        if rel_coord[0] == 0:
            return float("inf") if rel_coord[1] > 0 else float("-inf")
        return rel_coord[1] / rel_coord[0]

    def len(self) -> int:
        rel_coord = self.rel_coord()
        return abs(rel_coord[0]) + abs(rel_coord[1])

    def __str__(self) -> str:
        return f"Act({self.src_coord} -> {self.dst_coord})"

    def copy(self) -> "Action":
        return Action(
            self.src_qtype,
            self.src_qid,
            self.src_coord,
            self.dst_qtype,
            self.dst_qid,
            self.dst_coord,
            self.dist,
            self.dur,
            self.type,
        )

    @staticmethod
    def rel_coord_between(src_coord: tuple[int, int], dst_coord: tuple[int, int]) -> tuple[int, int]:
        return dst_coord[0] - src_coord[0], dst_coord[1] - src_coord[1]
