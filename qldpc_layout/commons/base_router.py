import itertools
import logging
from abc import ABC, abstractmethod
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from matplotlib.axes import Axes

from ..action import Action
from ..commons import GridQubit
from ..vis import draw_grid_with_actions_in_group

logger = logging.getLogger(__name__)

Coord = tuple[int, int]


@dataclass
class CXType:
    src_qtype: str
    dst_qtype: str
    matrix_i: int

    def __str__(self) -> str:
        return f"CX({self.src_qtype},{self.dst_qtype},{self.matrix_i})"


@dataclass
class OnePassResult:
    """Statistics of one pass of the router."""

    round_phase_act_moves: list[list[list[list[str]]]] = field(default_factory=list)
    round_step_swaps: list[list[list[tuple[Coord, Coord]]]] = field(default_factory=list)
    round_acts: list[list[Action]] = field(default_factory=list)  # act in each round
    grid_history: list[np.ndarray] = field(default_factory=list)
    max_distance_cnot: int = 0
    max_duration_cnot: int = 0
    round_max_duration_cnot: list[int] = field(default_factory=list)
    n_swaps_at_critical_path: int = 0
    n_rounds: int = 0
    n_acts: int = 0
    n_steps_for_moves: int = 0
    n_steps_for_swaps: int = 0
    is_built: bool = False

    def get_round_to_n_routed_acts(self) -> list[int]:
        return [len(acts) for acts in self.round_acts]

    def build(self):
        if self.is_built:
            return

        self.n_rounds = 0
        self.n_acts = sum([len(acts) for acts in self.round_acts])

        for round_id in range(len(self.round_phase_act_moves)):
            n_acts_cur_round = len(self.round_acts[round_id])
            if n_acts_cur_round == 0:
                continue
            self.n_rounds += 1
            total_dists = np.zeros(n_acts_cur_round, dtype=np.int_)
            cur_duration_cnot = 0

            # 1. If there are swaps:
            if self.round_step_swaps:  # only for two-way swap; for bosonic, it is []
                n_steps = len(self.round_step_swaps[round_id])
                self.n_steps_for_swaps += n_steps
                total_dists += np.array([n_steps] * n_acts_cur_round)  # every act has the same n_steps swaps
                self.n_swaps_at_critical_path += n_steps
                cur_duration_cnot += n_steps

            # 2. If there are moves:
            for phase_id in range(len(self.round_phase_act_moves[round_id])):
                act_to_moves = self.round_phase_act_moves[round_id][phase_id]
                n_moves_lst = []
                n_dur_lst = []
                for _, moves in enumerate(act_to_moves):
                    assert len(moves) == len(act_to_moves[0]), f"{len(moves)=}, {len(act_to_moves[0])=}"
                    n_moves = get_n_moves(moves)
                    n_moves_lst.append(n_moves)
                    n_dur = get_dur(moves)
                    n_dur_lst.append(n_dur)
                total_dists += np.array(n_moves_lst)

                max_n_moves = max(n_moves_lst)
                max_n_dur = max(n_dur_lst)
                arr = np.array(act_to_moves, dtype=np.str_)
                assert arr.shape == (
                    len(act_to_moves),
                    len(act_to_moves[0]),
                ), f"{arr.shape=}, {len(act_to_moves)=}, {len(act_to_moves[0])=}"
                assert max_n_moves <= max_n_dur, f"{max_n_moves=}, {max_n_dur=}"
                if max_n_dur < arr.shape[1]:
                    assert np.all(arr[:, max_n_dur] == ""), f"{arr[:, max_n_dur]=}, {max_n_dur=}"
                if max_n_dur > 0:
                    assert not np.all(arr[:, max_n_dur - 1] == ""), f"{arr[:, max_n_dur-1]=}, {max_n_dur=}"

                self.n_swaps_at_critical_path += max_n_dur
                cur_duration_cnot += max_n_dur
                self.n_steps_for_moves += max_n_moves

            assert np.all(total_dists > 0), f"{total_dists=}, {round_id=}"

            self.max_duration_cnot = max(self.max_duration_cnot, cur_duration_cnot)
            self.max_distance_cnot = max(self.max_distance_cnot, int(np.max(total_dists)))

            # 3. Update Actions
            new_round_acts = []
            for act_id, act in enumerate(self.round_acts[round_id]):
                new_act = deepcopy(act)
                assert total_dists[act_id] > 0, f"{total_dists[act_id]=}, {act=}, {round_id=}"
                assert cur_duration_cnot >= total_dists[act_id], f"{
                    cur_duration_cnot=}, {total_dists[act_id]=}, {act=}, {round_id=}"
                new_act.dist = int(total_dists[act_id])
                new_act.dur = cur_duration_cnot  # action in the same round having the same duration
                new_round_acts.append(new_act)
            self.round_max_duration_cnot.append(cur_duration_cnot)
            self.round_acts[round_id] = new_round_acts

        self.is_built = True

    def get_util_rates(self, n: int) -> list[float]:
        util_rates = []
        for round_id in range(len(self.round_phase_act_moves)):
            n_acts_cur_round = len(self.round_acts[round_id])
            if n_acts_cur_round == 0:
                continue
            util_rates.append(n_acts_cur_round / (n // 2))
        return util_rates

    def __str__(self) -> str:
        s = "[OnePassResult]\n"
        s += f"Total number of actions: {self.n_acts}\n"
        s += f"Total critical path length: {self.n_swaps_at_critical_path}\n"
        s += f"Max distance of cnot: {self.max_distance_cnot}\n"
        s += f"Max duration of cnot: {self.max_duration_cnot}\n"
        s += f"Total number of rounds: {self.n_rounds}\n"
        s += f"Total number of steps for moves: {self.n_steps_for_moves}\n"
        s += f"Total number of steps for swaps: {self.n_steps_for_swaps}\n"
        return s


@dataclass
class SyndromeExtractionResult:
    n_swaps_at_critical_path: int = 0  # total time usage for whole syndrome extraction circuit
    max_distance_cnot: int = 0  # the distance of the longest cnot
    max_duration_cnot: int = 0  # the duration of the longest cnot, one-way trip, unit: SWAP gates
    n_rounds: int = 0
    one_pass_rsts: list[OnePassResult] = field(default_factory=list)

    def add_one_pass_result(self, rst: OnePassResult):
        self.n_swaps_at_critical_path += rst.n_swaps_at_critical_path
        self.max_distance_cnot = max(self.max_distance_cnot, rst.max_distance_cnot)
        self.max_duration_cnot = max(self.max_duration_cnot, rst.max_duration_cnot)
        self.n_rounds += rst.n_rounds
        self.one_pass_rsts.append(rst)

    def get_total_duration(self, get_full_trip_dur_fn: Callable[[int], float]) -> float:
        """Get the total duration of the syndrome extraction circuit.

        Args:
            get_full_trip_dur_fn (Callable[[int], float]): a function that returns \
                the duration (unit: us) of a full trip. The input is the duration \
                of a one-way trip in unit of SWAP gates.

        Returns:
            float: the total duration of the syndrome extraction circuit
        """
        total_dur = 0.0
        for op_rst in self.one_pass_rsts:
            for round_id, dur in enumerate(op_rst.round_max_duration_cnot):
                total_dur += get_full_trip_dur_fn(dur)
        return total_dur

    def get_round_to_n_routed_acts(self) -> list[int]:
        round_to_n_routed_acts: list[int] = []
        for op_rst in self.one_pass_rsts:
            round_to_n_routed_acts.extend(op_rst.get_round_to_n_routed_acts())
        return round_to_n_routed_acts

    def __str__(self) -> str:
        s = "[SyndromeExtractionResult]\n"
        s += f"Total critical path length: {self.n_swaps_at_critical_path}\n"
        s += f"Max distance of cnot: {self.max_distance_cnot}\n"
        s += f"Max duration of cnot: {self.max_duration_cnot}\n"
        s += f"Total number of rounds: {self.n_rounds}\n"
        #     s += f"One pass result {i}:\n{one_pass_rst}\n"
        return s


class BaseRouter(ABC):
    def __init__(self, **kwargs) -> None:
        self.grid = np.empty((0, 0), dtype=GridQubit)
        self.figs: list[tuple[Callable[[Axes, bool, bool, bool], None], str]] = []
        self.snaps: list[tuple[np.ndarray, list[Action], list[Coord]]] = []
        self.kwargs = kwargs

    @abstractmethod
    def decompose(self, *args, **kwargs) -> list[list[Action]]:
        raise NotImplementedError()

    @staticmethod
    def reverse_moves(moves: list[str]) -> list[str]:
        reversed_moves = []
        for move in moves[::-1]:
            if move == "U":
                reversed_moves.append("D")
            elif move == "D":
                reversed_moves.append("U")
            elif move == "L":
                reversed_moves.append("R")
            elif move == "R":
                reversed_moves.append("L")
            elif move == "":
                reversed_moves.append("")
            else:
                raise ValueError("Invalid move")
        return reversed_moves

    @abstractmethod
    def get_moves(self, act: Action, cur_coord: Coord) -> list[list[str]]:
        """Get the moves of the action. Placeholder for different routers.
        If you want to reuse BaseRouter.run(), you just need to implement this method.

        Args:
            act (Action): the action to be moved
            cur_coord (Coord): the current coordinate of the action starting from act.src_coord

        Returns:
            list[list[str]]: phase_to_moves[phase_id][act_id][move_id] is the move of the act_id-th action in the phase_id-th phase
        """
        raise NotImplementedError()

    @abstractmethod
    def run(self, *args, **kwargs) -> OnePassResult:
        raise NotImplementedError()

    @staticmethod
    def get_phase_to_act_to_moves(
        acts: list[Action], cur_coords: list[Coord], get_moves_fn: Callable[[Action, Coord], list[list[str]]]
    ) -> list[list[list[str]]]:
        phase_to_act_to_moves: list[list[list[str]]] = [[]]
        max_n_moves = 0
        for i, (cur_coord, act) in enumerate(zip(cur_coords, acts)):
            moves_lst = get_moves_fn(act, cur_coord)
            logger.debug(f"act-{i}, {act.src_coord} -> {cur_coord} -> {act.dst_coord}, {moves_lst}")
            for k in range(len(moves_lst)):
                if len(phase_to_act_to_moves) <= k:
                    phase_to_act_to_moves.append([])
                phase_to_act_to_moves[k].append(moves_lst[k].copy())
                max_n_moves = max(max_n_moves, len(moves_lst[k]))

        # extend the moves to the same length
        for k in range(len(phase_to_act_to_moves)):
            for act_id in range(len(phase_to_act_to_moves[k])):
                n_moves = len(phase_to_act_to_moves[k][act_id])
                phase_to_act_to_moves[k][act_id] = phase_to_act_to_moves[k][act_id] + [""] * (
                    max_n_moves - n_moves
                )

        return phase_to_act_to_moves

    @staticmethod
    def next_coord(coord: tuple[int, int], direction: str) -> tuple[int, int]:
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
        return dst

    @abstractmethod
    def parallel_moves_fn(
        self,
        acts: list[Action],
        cur_coords: list[tuple[int, int]],
        phase_to_act_to_moves: list[list[list[str]]],
        reverse: bool = False,
    ) -> list[tuple[int, int]]:
        raise NotImplementedError()

    def parallel_moves_with_swaps(
        self,
        acts: list[Action],
        cur_coords: list[tuple[int, int]],
        phase_to_act_to_moves: list[list[list[str]]],
        reverse: bool = False,
    ) -> list[tuple[int, int]]:
        """Move the qubits (qumodes) in parallel. Keep track of the qubits' coordinates in cur_coords and
        return the new coordinates after moving. Assumes that the moves can cross, i.e. two moves
        that swap two qumodes are allowed.

        Args:
            cur_coords (list[Coord]): the coordinates of the qubits before moving
            phase_to_act_to_moves (list[list[list[str]]]): phase_to_act_to_moves[phase_id][act_id][step_id]
            is the move of the act_id-th action in the step_id-th step of the phase_id-th phase

        Returns:
            list[Coord]: the coordinates of the qubits after moving
        """
        cur_coords = deepcopy(cur_coords)
        src_qumodes = [deepcopy(self.grid[coord]) for coord in cur_coords]
        coord_to_qumodes = {coord: deepcopy(self.grid[coord]) for coord in cur_coords}
        for phase_id in range(len(phase_to_act_to_moves)):
            # moves in the same phase are conflict-free and parallelizable
            act_to_moves = phase_to_act_to_moves[phase_id]
            # n_steps_max = max([len(moves) for moves in act_to_moves])
            n_steps_max = max([get_dur(moves) for moves in act_to_moves])
            for step_id in range(n_steps_max):
                if self.kwargs.get("vis", False) and not reverse:
                    self.figs.append(
                        (
                            _create_draw_fn(deepcopy(self.grid), deepcopy(acts), deepcopy(cur_coords)),
                            f"Phase {phase_id}, Step {step_id}",
                        )
                    )
                    self.snaps.append((deepcopy(self.grid), deepcopy(acts), deepcopy(cur_coords)))
                # get the next coordinates for all actions in this step
                next_coords = []
                for act_id, moves in enumerate(act_to_moves):
                    if moves[step_id] == "":
                        next_coord = cur_coords[act_id]
                    else:
                        next_coord = self.next_coord(cur_coords[act_id], moves[step_id])
                    next_coords.append(next_coord)

                # check if the next coordinates are valid
                swap_act_id_pairs = []
                for act_id, next_coord in enumerate(next_coords):
                    assert isinstance(self.grid[cur_coords[act_id]], GridQubit), f"{
                        type(self.grid[cur_coords[act_id]])
                    }"
                    assert isinstance(src_qumodes[act_id], GridQubit), f"{type(src_qumodes[act_id])}"
                    assert self.grid[cur_coords[act_id]] == src_qumodes[act_id], (
                        f"{act_id=}, {phase_id=}, {step_id=}, move={moves[step_id]}, cur_coord={cur_coords[act_id]}, "
                        f"cur_qumode={self.grid[cur_coords[act_id]]} != src_qumode={src_qumodes[act_id]}, "
                        f"might be moved by other actions"
                    )

                    if next_coord != cur_coords[act_id] and next_coord in coord_to_qumodes:
                        act_id_other = src_qumodes.index(coord_to_qumodes[next_coord])
                        if next_coords[act_id_other] != cur_coords[act_id]:  # not a swap
                            ss = (
                                f"{act_id=}, {phase_id=}, {step_id=}, move={moves[step_id]}, cur_coord={cur_coords[act_id]}, "
                                f"Qumode={coord_to_qumodes[next_coord]} at {next_coord} belonging to "
                                f"act_id={act_id_other} (going to {next_coords[act_id_other]}) "
                                f"should not be moved"
                            )
                            raise ValueError(ss)
                        swap_act_id_pairs.append((act_id, act_id_other))

                # update the swaps first
                moved = set()
                for act_id1, act_id2 in swap_act_id_pairs:
                    if act_id1 in moved and act_id2 in moved:
                        continue
                    assert act_id1 not in moved and act_id2 not in moved, f"{act_id1=}, {act_id2=}, {moved=}"
                    self.grid[cur_coords[act_id1]], self.grid[cur_coords[act_id2]] = (
                        self.grid[cur_coords[act_id2]],
                        self.grid[cur_coords[act_id1]],
                    )
                    coord_to_qumodes[cur_coords[act_id1]], coord_to_qumodes[cur_coords[act_id2]] = (
                        coord_to_qumodes[cur_coords[act_id2]],
                        coord_to_qumodes[cur_coords[act_id1]],
                    )
                    cur_coords[act_id1], cur_coords[act_id2] = cur_coords[act_id2], cur_coords[act_id1]
                    moved.add(act_id1)
                    moved.add(act_id2)

                # update non-swapped qumodes
                for act_id, next_coord in enumerate(next_coords):
                    if act_id in moved:
                        continue
                    if next_coord == cur_coords[act_id]:
                        continue
                    tmp = cur_coords[act_id]
                    self.grid[cur_coords[act_id]], self.grid[next_coord] = (
                        self.grid[next_coord],
                        self.grid[cur_coords[act_id]],
                    )
                    coord_to_qumodes[next_coord] = coord_to_qumodes.pop(tmp)
                    cur_coords[act_id] = next_coord

        # visualize the last step of each phase
        if self.kwargs.get("vis", False) and not reverse:
            self.figs.append(
                (
                    _create_draw_fn(deepcopy(self.grid), deepcopy(acts), deepcopy(cur_coords)),
                    f"Phase {phase_id}, Step {step_id}",
                )
            )
            self.snaps.append((deepcopy(self.grid), deepcopy(acts), deepcopy(cur_coords)))

        return cur_coords

    def parallel_moves_enhanced(
        self,
        acts: list[Action],
        cur_coords: list[tuple[int, int]],
        phase_to_act_to_moves: list[list[list[str]]],
        reverse: bool = False,
    ) -> list[tuple[int, int]]:
        """Move the qubits (qumodes) in parallel. Keep track of the qubits' coordinates in cur_coords and
        return the new coordinates after moving. Assumes that the moves are conflict-free and parallelizable.
        That is, no two moves of different actions will move the same qumode.

        Args:
            cur_coords (list[Coord]): the coordinates of the qubits before moving
            phase_to_act_to_moves (list[list[list[str]]]): phase_to_act_to_moves[phase_id][act_id][step_id]
            is the move of the act_id-th action in the step_id-th step of the phase_id-th phase

        Returns:
            list[Coord]: the coordinates of the qubits after moving
        """
        cur_coords = deepcopy(cur_coords)
        src_qumodes = [deepcopy(self.grid[coord]) for coord in cur_coords]
        coord_to_qumodes = {coord: deepcopy(self.grid[coord]) for coord in cur_coords}
        for phase_id in range(len(phase_to_act_to_moves)):
            # moves in the same phase are conflict-free and parallelizable
            act_to_moves = phase_to_act_to_moves[phase_id]
            # n_steps_max = max([len(moves) for moves in act_to_moves])
            n_steps_max = max([get_dur(moves) for moves in act_to_moves])
            for step_id in range(n_steps_max):
                if self.kwargs.get("vis", False) and not reverse:
                    self.figs.append(
                        (
                            _create_draw_fn(deepcopy(self.grid), deepcopy(acts), deepcopy(cur_coords)),
                            f"Phase {phase_id}, Step {step_id}",
                        )
                    )
                    self.snaps.append((deepcopy(self.grid), deepcopy(acts), deepcopy(cur_coords)))
                # get the next coordinates for all actions in this step
                next_coords = []
                for act_id, moves in enumerate(act_to_moves):
                    if moves[step_id] == "":
                        next_coord = cur_coords[act_id]
                    else:
                        next_coord = self.next_coord(cur_coords[act_id], moves[step_id])
                    next_coords.append(next_coord)

                # check if the next coordinates are valid
                for act_id, next_coord in enumerate(next_coords):
                    assert isinstance(self.grid[cur_coords[act_id]], GridQubit), f"{
                        type(self.grid[cur_coords[act_id]])
                    }"
                    assert isinstance(src_qumodes[act_id], GridQubit), f"{type(src_qumodes[act_id])}"
                    assert self.grid[cur_coords[act_id]] == src_qumodes[act_id], (
                        f"{act_id=}, {phase_id=}, {step_id=}, move={moves[step_id]}, cur_coord={cur_coords[act_id]}, "
                        f"cur_qumode={self.grid[cur_coords[act_id]]} != src_qumode={src_qumodes[act_id]}, "
                        f"might be moved by other actions"
                    )

                    if next_coord != cur_coords[act_id] and next_coord in coord_to_qumodes:
                        act_id_other = src_qumodes.index(coord_to_qumodes[next_coord])
                        ss = (
                            f"{act_id=}, {phase_id=}, {step_id=}, move={moves[step_id]}, cur_coord={cur_coords[act_id]}, "
                            f"Qumode={coord_to_qumodes[next_coord]} at {next_coord} belonging to "
                            f"act_id={act_id_other} "
                            f"should not be moved"
                        )
                        raise ValueError(ss)

                # update the grid in batch
                for act_id, next_coord in enumerate(next_coords):
                    if next_coord == cur_coords[act_id]:
                        continue
                    self.grid[cur_coords[act_id]], self.grid[next_coord] = (
                        self.grid[next_coord],
                        self.grid[cur_coords[act_id]],
                    )
                    coord_to_qumodes[next_coord] = coord_to_qumodes.pop(cur_coords[act_id])
                    cur_coords[act_id] = next_coord

        return cur_coords

    def run_by_round_acts(self, round_to_acts: list[list[Action]]) -> OnePassResult:
        rst = OnePassResult()
        # rst.cx_types = cx_types
        rst.grid_history.append(deepcopy(self.grid))
        rst.round_acts = round_to_acts
        for round_id, acts in enumerate(round_to_acts):
            # phase_to_act_to_moves[i][j] is the moves (list[str]) of the j-th action in the i-th phase
            cur_coords = [act.src_coord for act in acts]
            phase_to_act_to_moves = self.get_phase_to_act_to_moves(acts, cur_coords, self.get_moves)
            reversed_phase_to_act_to_moves = self.reverse_phase_to_act_to_moves(phase_to_act_to_moves)

            # swap in parallel
            cur_coords = self.parallel_moves_fn(acts, cur_coords, phase_to_act_to_moves)
            self.check_actions_in_one_round(acts, rst.grid_history[-1])
            rst.grid_history.append(deepcopy(self.grid))

            # swap back
            cur_coords = self.parallel_moves_fn(acts, cur_coords, reversed_phase_to_act_to_moves, reverse=True)
            self.check_actions_in_one_round(acts, rst.grid_history[-1], reverse=True)
            rst.grid_history.append(deepcopy(self.grid))
            rst.round_phase_act_moves.append(deepcopy(phase_to_act_to_moves))

            assert np.all(cur_coords == [act.src_coord for act in acts]), (
                "The coordinates should be the same as the round start"
            )
            assert np.all(self.grid == rst.grid_history[-3]), "The grid should be the same as the round start"

        rst.build()
        assert rst.n_acts == sum([len(acts) for acts in round_to_acts])
        return rst

    # helper functions
    @staticmethod
    def reverse_phase_to_act_to_moves(phase_to_act_to_moves: list[list[list[str]]]) -> list[list[list[str]]]:
        reversed_phase_to_act_to_moves = deepcopy(phase_to_act_to_moves)
        reversed_phase_to_act_to_moves.reverse()  # reverse the order of phases
        n_acts = len(phase_to_act_to_moves[0])
        for phase_id in range(len(phase_to_act_to_moves)):
            for act_id in range(n_acts):
                moves: list[str] = reversed_phase_to_act_to_moves[phase_id][act_id]
                reversed_phase_to_act_to_moves[phase_id][act_id] = BaseRouter.reverse_moves(moves)
        return reversed_phase_to_act_to_moves

    # ----------------- Checkers -----------------
    def check_actions_in_one_round(self, acts: list[Action], prev_grid: np.ndarray, reverse: bool = False):
        for act_id, act in enumerate(acts):
            if reverse:
                act = act.reverse()
            cur_qubit_on_dst = self.grid[act.dst_coord]
            prev_qubit_on_src = prev_grid[act.src_coord]
            assert (
                cur_qubit_on_dst.qid == prev_qubit_on_src.qid
                and cur_qubit_on_dst.qubit_type == prev_qubit_on_src.qubit_type
            ), (
                f"{act_id=}, {act}: Prev {prev_qubit_on_src} at {act.src_coord} is not moved to {prev_grid[act.dst_coord]} at {act.dst_coord}, "
                f"but to {cur_qubit_on_dst} instead;"
            )
            # , which was previously at {
            #         self.layout.find_coord(prev_grid, cur_qubit_on_dst.qubit_type, cur_qubit_on_dst.qid)}"

    @staticmethod
    def get_moves_directly(src: Coord, dst: Coord, axis: int) -> list[str]:
        assert axis in [0, 1], "Invalid axis"
        if src[axis] == dst[axis]:
            return []

        shift = dst[axis] - src[axis]
        if axis == 0:  # move along the vertical axis
            move = BaseRouter.get_move(src, dst, axis)
        else:  # move along the horizontal axis
            move = BaseRouter.get_move(src, dst, axis)

        return [move] * abs(shift)

    @staticmethod
    def get_move(src: Coord, dst: Coord, axis: int) -> str:
        assert axis in [0, 1], "Invalid axis"
        if src[axis] == dst[axis]:
            return ""

        shift = dst[axis] - src[axis]
        if axis == 0:  # move along the vertical axis
            move = "D" if shift > 0 else "U"
        else:  # move along the horizontal axis
            move = "R" if shift > 0 else "L"
        return move

    # @staticmethod
    def are_two_moves_path_conflict_free(
        self, cur_coord1: Coord, moves_lst1: list[list[str]], cur_coord2: Coord, moves_lst2: list[list[str]]
    ) -> bool:
        if cur_coord1 == cur_coord2:
            return False

        """Allow swap conflict only. No vertex conflict, following conflict, or cyclic conflict."""
        for moves1, moves2 in itertools.zip_longest(moves_lst1, moves_lst2, fillvalue=[]):
            for move1, move2 in itertools.zip_longest(moves1, moves2, fillvalue=""):
                prev_coord1 = cur_coord1
                prev_coord2 = cur_coord2
                if move1 != "":
                    cur_coord1 = self.next_coord(cur_coord1, move1)
                if move2 != "":
                    cur_coord2 = self.next_coord(cur_coord2, move2)

                # vertex conflict
                if cur_coord1 == cur_coord2:
                    return False

                # following conflict or swap conflict or cyclic conflict
                if prev_coord1 == cur_coord2 or prev_coord2 == cur_coord1:
                    if prev_coord1 == cur_coord2 and prev_coord2 == cur_coord1:
                        continue
                    else:
                        return False

        return True

    def are_two_groups_conflict_free(self, group1: list[Action], group2: list[Action]) -> bool:
        for act1 in group1:
            for act2 in group2:
                moves_lst1 = self.get_moves(act1, act1.src_coord)
                moves_lst2 = self.get_moves(act2, act2.src_coord)
                if not self.are_two_moves_path_conflict_free(
                    act1.src_coord, moves_lst1, act2.src_coord, moves_lst2
                ):
                    return False
        return True


def _create_draw_fn(
    grid: np.ndarray, acts: list[Action], cur_coords: list[tuple[int, int]]
) -> Callable[[Axes, bool, bool, bool], None]:
    X_acts = []
    X_cur_coords = []
    Z_acts = []
    Z_cur_coords = []
    for act, cur_coord in zip(acts, cur_coords):
        if act.src_qtype == "X":
            X_acts.append(act)
            X_cur_coords.append(cur_coord)
        elif act.src_qtype == "Z":
            Z_acts.append(act)
            Z_cur_coords.append(cur_coord)
        else:
            raise ValueError(f"Invalid act type: {act.src_qtype}")

    def draw_fn(ax: Axes, vis_dir: bool, vis_mode: bool, vis_act_id: bool):
        draw_grid_with_actions_in_group(
            deepcopy(grid),
            [deepcopy(X_acts), deepcopy(Z_acts)],
            [deepcopy(X_cur_coords), deepcopy(Z_cur_coords)],
            True,
            vis_dir,
            None,
            None,
            ax,
            ["red", "blue"],
            vis_mode,
            vis_act_id,
        )

    return draw_fn


def group_actions_by_greedy(
    acts_lst: list[list[Action]],
    are_two_act_groups_conflict_free_fn: Callable[[list[Action], list[Action]], bool],
    one_action_per_group: bool = False,
    last_round_acts: list[Action] | None = None,
) -> list[list[Action]]:
    if len(acts_lst) == 0:
        return []

    n_total_acts = sum(len(acts) for acts in acts_lst)
    rounds: list[list[Action]] = []

    if one_action_per_group:
        sorted_acts_lst = []
        for acts in acts_lst:
            for act in acts:
                sorted_acts_lst.append([act])

        sorted_acts_lst = sorted(
            sorted_acts_lst, key=lambda single_act_lst: single_act_lst[0].len(), reverse=True
        )
        assert len(sorted_acts_lst) == n_total_acts
    else:
        sorted_acts_lst = sorted(acts_lst, key=len, reverse=True)

    current_round: list[list[Action]] = [] if last_round_acts is None else [last_round_acts]
    remaining_acts: list[list[Action]] = []
    while sorted_acts_lst:
        for acts in sorted_acts_lst:
            if not current_round or all(
                are_two_act_groups_conflict_free_fn(acts, group) for group in current_round
            ):
                current_round.append(acts)
            else:
                remaining_acts.append(acts)

        # complete the current round
        rounds.append([act for group in current_round for act in group])
        sorted_acts_lst = remaining_acts
        current_round = []
        remaining_acts = []

    check_n_total_actions(rounds, n_total_acts + (len(last_round_acts) if last_round_acts is not None else 0))
    return rounds


def check_n_total_actions(acts_lst: list[list[Action]], n_total_acts: int) -> None:
    _n_total_actions = sum([len(acts) for acts in acts_lst])
    assert n_total_acts == _n_total_actions, (
        f"n_total_acts should be {n_total_acts}, but got {_n_total_actions}"
    )


def get_n_moves(moves: list[str]) -> int:
    """Qumode might wait in the middle or at the end."""
    n_moves = 0
    for move in moves:
        if move != "":
            n_moves += 1
    return n_moves


def get_dur(moves: list[str]) -> int:
    """Duration: start at the moves[0] and end at the last non-empty move.
    Even though moves[0] might be empty, we still consider it as the start.
    """
    last_move_idx = next((i for i, move in enumerate(moves[::-1]) if move != ""), len(moves))
    n_moves = len(moves) - last_move_idx
    if n_moves > 0:
        assert moves[n_moves - 1] != "", f"{moves=}, {n_moves=}"
    if n_moves < len(moves) - 1:
        assert moves[n_moves] == "", f"{moves=}, {n_moves=}"
    return n_moves
