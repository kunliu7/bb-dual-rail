from typing import TypeVar

import numpy as np
from numpy.typing import NDArray

KEY_TYPE = TypeVar("KEY_TYPE")
VALUE_TYPE = TypeVar("VALUE_TYPE")


def invert_map(dictionary: dict[KEY_TYPE, VALUE_TYPE]) -> dict[VALUE_TYPE, KEY_TYPE]:
    """Invert a dictionary mapping."""
    return {v: k for k, v in dictionary.items()}


def cyclic_shift_matrix(l: int) -> NDArray[np.int_]:
    arr = np.eye(l, dtype=np.int_)
    return np.roll(arr, axis=1, shift=1)
