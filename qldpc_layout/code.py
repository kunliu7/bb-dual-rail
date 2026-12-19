from abc import ABC, abstractmethod
from typing import override

import galois
import numpy as np
import qldpc
from numpy.linalg import matrix_power, matrix_rank
from numpy.typing import NDArray

from .tables import code_rows
from .utils import cyclic_shift_matrix, invert_map


class BaseCode(ABC):
    """
    Base class for all codes. Manage two identifier systems for qubits and checks:
    1. Unique ID (UID): a unique integer ID for all the data and check qubits. Usage: stim circuit construction.
    2. Qubit Type and Qubit ID (QTYPE, QID): a code-specific qubit type and 2D position (row, col) in the layout.
       Usage: get_interacting_qids, get_qtype, etc.
    """

    def __init__(self, _code: qldpc.codes.CSSCode, d: int | None = None) -> None:
        self._code = _code
        self._d = d

    @property
    def num_checks(self) -> int:
        return self._code.num_checks

    @property
    def n(self) -> int:
        return self._code.num_qubits

    @property
    def k(self) -> int:
        return self._code.dimension

    @property
    def d(self) -> int:
        assert self._d is not None
        return self._d

    @property
    def Hx(self) -> NDArray[np.int_]:
        return np.array(self._code.matrix_x).astype(np.int_)

    @property
    def Hz(self) -> NDArray[np.int_]:
        return np.array(self._code.matrix_z).astype(np.int_)

    @abstractmethod
    def get_logical_supports(self, lop_type: str) -> list[list[int]]:
        raise NotImplementedError("Subclasses must implement this method")


class BBCode(BaseCode):
    def __init__(
        self,
        n: int,
        k: int,
        d: int,
        is_max_d: bool,  # general code params
        l: int,
        m: int,
        a_pows: list[tuple[int, int]],
        b_pows: list[tuple[int, int]],
    ):  # BB specific params
        """
        Initialize a Bivariate Bicycle (BB) code.

        Parameters:
        l, m : int
            Dimensions of the code. Total number of qubits is l*m.
        a_pows : list of tuples
            Powers for the A terms. Each tuple is (x_power, y_power).
            E.g. [[144, 12, 12]]: A_i = { x^3, y, y^2 }, B_i = { y^3, x, x^2 }. Then
            a_pows = [(3, 0), (0, 1), (0, 2)], b_pows = [(0, 3), (1, 0), (2, 0)].
        b_pows : list of tuples
            Powers for the B terms. Each tuple is (x_power, y_power).

        Example:
        """
        # Verify that we have 3 terms each for A and B
        assert len(a_pows) == 3 and len(b_pows) == 3, "Must have 3 terms each for A and B"

        # super().__init__(n, k, d, is_max_d)
        self.l = l
        self.m = m
        self.lm = l * m

        # 2*l*m
        self.dlm = 2 * self.lm

        # l*m*l*m
        self.lmsq = self.lm * self.lm

        # ------------------- matrices in form of dictionaries: fasten the query -------------------
        self.a_pows = [pow for pow in a_pows]
        self.b_pows = [pow for pow in b_pows]

        # Check qubit id to data qubit ids
        self.a = [self.xypow(pow[0], pow[1]) for pow in a_pows]
        self.b = [self.xypow(pow[0], pow[1]) for pow in b_pows]

        # Data qubit id to check qubit ids
        self.a_inv = [invert_map(a) for a in self.a]
        self.b_inv = [invert_map(b) for b in self.b]

        self.maxlength = int(np.ceil(np.log10((self.m - 1) * self.m + self.l - 0.9)))

        data_to_check_mappings = {
            ("L", "X"): "a_inv",
            ("L", "Z"): "b",
            ("R", "X"): "b_inv",
            ("R", "Z"): "a",
        }
        check_to_data_mappings = {
            ("X", "L"): "a",
            ("Z", "L"): "b_inv",
            ("X", "R"): "b",
            ("Z", "R"): "a_inv",
        }

        self.mapping_matrices_dict = data_to_check_mappings | check_to_data_mappings
        # Set up connections
        self.setup_connections()

        # ------------------- matrices in form of numpy arrays: for computation -------------------
        self.field = galois.GF(2)
        self.x = np.kron(cyclic_shift_matrix(self.l), np.eye(self.m))
        self.y = np.kron(np.eye(self.l), cyclic_shift_matrix(self.m))

        self.As = [matrix_power(self.x, pow[0]) @ matrix_power(self.y, pow[1]) for pow in a_pows]
        self.Bs = [matrix_power(self.x, pow[0]) @ matrix_power(self.y, pow[1]) for pow in b_pows]

        self.A = np.array(sum(self.As)).astype(np.int_) % 2
        self.B = np.array(sum(self.Bs)).astype(np.int_) % 2

        Hx = np.hstack([self.A, self.B])
        Hz = np.hstack([self.B.T, self.A.T])

        self.H = galois.GF2(
            np.block(
                [
                    [Hx, np.zeros((Hx.shape[0], Hz.shape[1]), dtype=np.int_)],
                    [np.zeros((Hz.shape[0], Hx.shape[1]), dtype=np.int_), Hz],
                ]
            )
        )

        H_rank = galois.GF2(self.H).row_space().shape[0]

        k = 2 * (Hz.T.shape[1] - matrix_rank(self.field(Hz.T)))
        assert n - H_rank == k
        _code = qldpc.codes.CSSCode(Hx, Hz)
        super().__init__(_code, d)

    @staticmethod
    def from_n(n: int) -> "BBCode":
        row = code_rows()[int(n)]

        def powers(name):
            return [tuple(map(int, row[f"{name}{i}"].split(","))) for i in (1, 2, 3)]

        bound = row["d"].startswith("<=")
        return BBCode(
            int(n),
            int(row["k"]),
            int(row["d"].removeprefix("<=")),
            bound,
            int(row["l"]),
            int(row["m"]),
            powers("A"),
            powers("B"),
        )

    @staticmethod
    def get_all_codes() -> list["BBCode"]:
        return [BBCode.from_n(n) for n in code_rows()]

    @staticmethod
    def get_fake_code(l: int, m: int) -> "BBCode":
        n = 2 * l * m
        return BBCode(n, -1, -1, False, l, m, [(-1, -1), (-1, -1), (-1, -1)], [(-1, -1), (-1, -1), (-1, -1)])

    def xypow(self, xexp: int, yexp: int) -> dict[int, int]:
        """The matrix :math:`x^xexp \\otimes y^yexp` in the form of dictionary.
        key: row index, value: column index where the element is 1. By definition,
        it is a permutation matrix, so each row and column has exactly one 1.
        """
        x = self.xpow(xexp)
        y = self.ypow(yexp)

        # The permutation matrix is the Kronecker product of x and y
        return {i: y[x[i]] for i in range(self.lm)}

    def xpow(self, exponent: int) -> dict[int, int]:
        """The matrix :math:`(S_l \\otimes I_m)^exponent` in the form of dictionary.
        It shifts each index by xexp*m positions, wrapping around if it exceeds l*m."""
        return {i: (i + exponent * self.m) % self.lm for i in range(self.lm)}

    def ypow(self, exponent: int) -> dict[int, int]:
        """The matrix :math:`(I_l \\otimes S_m)^exponent` in the form of dictionary.
        This keeps the "block" of m elements that i belongs to (i//m),
        but shifts the position within that block."""
        return {i: self.m * (i // self.m) + ((i + exponent) % self.m) for i in range(self.lm)}

    def format_label(self, ind):
        """Format qubit label with leading zeros."""
        return f"{ind:0{self.maxlength}d}"

    def qtype_and_qid_to_label(self, qtype: str, qid: int) -> str:
        """Format qubit label with leading zeros."""
        return f"{qtype}{self.format_label(qid)}"

    def label_to_qtype_and_qid(self, label: str) -> tuple[str, int]:
        """Format qubit label with leading zeros."""
        return label[0], int(label[1:])

    def setup_connections(self):
        """Set up the connections between data qubits and check qubits."""
        self.x_connections = {
            f"X{self.format_label(ind)}": [
                f"L{self.format_label(self.a[0][ind])}",
                f"L{self.format_label(self.a[1][ind])}",
                f"L{self.format_label(self.a[2][ind])}",
                f"R{self.format_label(self.b[0][ind])}",
                f"R{self.format_label(self.b[1][ind])}",
                f"R{self.format_label(self.b[2][ind])}",
            ]
            for ind in range(self.lm)
        }

        self.z_connections = {
            f"Z{self.format_label(ind)}": [
                f"L{self.format_label(self.b_inv[0][ind])}",
                f"L{self.format_label(self.b_inv[1][ind])}",
                f"L{self.format_label(self.b_inv[2][ind])}",
                f"R{self.format_label(self.a_inv[0][ind])}",
                f"R{self.format_label(self.a_inv[1][ind])}",
                f"R{self.format_label(self.a_inv[2][ind])}",
            ]
            for ind in range(self.lm)
        }

        self.connections = {}
        self.connections.update(self.x_connections)
        self.connections.update(self.z_connections)

    def __str__(self):
        return f"BBCode(l={self.l}, m={self.m}, A={self.a_pows}, B={self.b_pows})"

    def monomial_to_qid(self, xexp: int, yexp: int) -> int:
        """Convert monomial x^a y^b to qubit id."""
        return xexp * self.m + yexp

    def qid_to_monomial(self, qid: int) -> tuple[int, int]:
        """Convert qubit id to monomial x^a y^b."""
        return qid // self.m, qid % self.m

    def get_interacting_qids(
        self, src_qubit: int, src_qtype: str, dst_qtype: str, matrix_i: int | None = None
    ) -> list[int]:
        """Get the qubit ids that interact with the given qubit id."""
        mapping_matrices = self.mapping_matrices_dict[(src_qtype, dst_qtype)]
        if isinstance(matrix_i, int):
            interacting_qid = self.__dict__[mapping_matrices][matrix_i][src_qubit]
            interacting_qids = [interacting_qid]
        else:
            interacting_qids = [self.__dict__[mapping_matrices][i][src_qubit] for i in range(3)]
        # interacting_qids = [mapping_matrices[i][src_qubit] for i in range(len(mapping_matrices))]
        return interacting_qids

    @override
    def get_logical_supports(self, lop_type: str) -> list[list[int]]:
        logicals = get_logical_vectors(self.Hx, self.Hz, lop_type)
        supps = []
        for logical in logicals:
            supp_cols = np.where(logical == 1)[0]
            supp_uids = supp_cols.tolist()
            supps.append(supp_uids)
        return supps


def get_logical_vectors(Hx: NDArray[np.int_], Hz: NDArray[np.int_], gen_type: str) -> list[NDArray[np.int_]]:
    """Use qldpc package to get logical operators."""
    css_code = qldpc.codes.CSSCode(Hx, Hz)
    n = Hx.shape[1]
    if gen_type == "X":
        logX = css_code.get_logical_ops(qldpc.objects.Pauli.X)
        logX = np.array(logX)
        for i in range(logX.shape[0]):
            assert np.all(logX[i][n:] == 0)
        new_logX = [one_X[:n] for one_X in logX]
        return new_logX
    elif gen_type == "Z":
        logZ = css_code.get_logical_ops(qldpc.objects.Pauli.Z)
        logZ = np.array(logZ)
        for i in range(logZ.shape[0]):
            one_Z = logZ[i]
            assert np.all(one_Z[:n] == 0)
        new_logZ = [one_Z[n:] for one_Z in logZ]
        return new_logZ
    else:
        raise ValueError("Invalid gen_type")
