from abc import ABC, abstractmethod
from typing import Any

import numpy as np


class GridQubit:
    """Qubit in the grid."""

    def __init__(self, qubit_type: str, qid: Any) -> None:
        self.qubit_type = qubit_type
        self.qid = qid

    def __repr__(self) -> str:
        return f"{self.qubit_type}{self.qid}"

    def label(self) -> str:
        return f"{self.qubit_type}{self.qid}"

    def __eq__(self, other: "GridQubit") -> bool:
        assert isinstance(other, GridQubit), f"{type(other)}"
        return self.qubit_type == other.qubit_type and self.qid == other.qid


class BaseLayout(ABC):
    def __init__(self) -> None:
        self.grid: np.ndarray = np.empty((0, 0), dtype=GridQubit)
        self.is_built: bool = False

    @abstractmethod
    def build(self) -> np.ndarray:
        """Build the layout"""
        raise NotImplementedError()

    @abstractmethod
    def get_coord(self, qtype: str, qid: int) -> tuple[int, int]:
        raise NotImplementedError()

    @staticmethod
    def shortest_shift(src: int, dst: int, Z: int) -> int:
        direct = dst - src
        if direct <= -Z // 2:
            shift = direct + Z
        elif direct > Z // 2:
            shift = direct - Z
        else:
            shift = direct
        return shift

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
