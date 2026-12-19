import itertools
import logging
from abc import abstractmethod

import numpy as np
import stim

from ..action import Action
from ..bb.routers.base_bb_router import SyndromeExtractionResult
from ..code import BaseCode
from ..commons.base_layout import BaseLayout
from ..commons.base_router import OnePassResult
from .backends import BaseBackend

logger = logging.getLogger(__name__)


class BaseSimulator:
    """Circuit-level simulation of syndrome extraction and logical readout.

    Three types of ids are used to describe all kinds of qubits in the simulator:
    1. (qubit type, qubit id): in BaseLayout.qubit_to_coord[qtype][qid].
    2. x_check_ids / z_check_ids & data_ids: correspond to rows & cols of the parity-check matrix, respectively.
    3. unique ids: in stim circuit, unique identifier for each qubit.
    """

    def __init__(
        self,
        code: BaseCode,
        layout: BaseLayout,
        n_cycles: int,
        backend: BaseBackend,
        se_rst: SyndromeExtractionResult | None,  # provide length and duration
    ):
        """Syndrome extraction with circuit-level noise.

        Args:
            code (BBCode): Bicycle bi-variate code
            layout (BaseLayout): Layout of the code
            n_cycles (int): Number of times to repeat the syndrome extraction circuit. Usually set to d of the code.
        """
        self.code = code
        self.layout = layout
        self.n_cycles = n_cycles
        self.backend = backend
        self.se_rst = se_rst

        # each qubit is assigned a unique id in stim.circuit, fixed for the whole simulation
        self._COORD_TO_UID: dict[tuple[int, int], int] = {}
        self._UID_TO_COORD: dict[int, tuple[int, int]] = {}

        # given (chk_uid, dat_uid), return the corresponding action. Static.
        self._UID_PAIR_TO_ACT: dict[tuple[int, int], Action] = {}

        # given a check qubit uid, return the total number of interactions it has. Static.
        self._CHK_UID_TO_ACTS_TOTAL: dict[int, int] = {}

        # given a check qubit uid, track the number of interactions that have been done. Dynamic.
        self._chk_uid_to_done_acts: dict[int, list[Action]] = {}

        # track the previous absolute measurement index for each qubit (including check and data qubits). Dynamic.
        # aim for setting detectors
        self._uid_to_prev_meas_abs_idx = [-1] * (self.code.num_checks + self.code.n)
        self._uid_to_curr_meas_abs_idx = [-1] * (self.code.num_checks + self.code.n)

        self.c = stim.Circuit()

    @abstractmethod
    def qtype_and_qid_to_uid(self, qtype: str, qid: int) -> int:
        raise NotImplementedError()

    def apply_state_prep(self, logical_op_type: str):
        """
        Apply state preparation to all qubits. The circuit will be in the logical space of the code.
        """
        assert logical_op_type in ["X", "Z"], "only X or Z logical operator is supported for now"
        for (row, col), qubit in np.ndenumerate(self.layout.grid):
            uid = self.qtype_and_qid_to_uid(qubit.qubit_type, qubit.qid)
            assert uid not in self._COORD_TO_UID, f"uid {uid} is duplicated"
            self._COORD_TO_UID[(row, col)] = uid
            self._UID_TO_COORD[uid] = (row, col)
            # label physical qubits using a tuple (row, col, round_id)
            self.c.append("QUBIT_COORDS", uid, (row, col, 0))
        self.c.append(f"R{logical_op_type}", self.all_dat_uids)  # type: ignore
        self.c.append("R", self.all_chk_uids)  # type: ignore
        self.apply_all_checks()

    def build_circ(self, logical_op_type: str):
        """Build the memory circuit."""
        assert logical_op_type in ["Z", "X"], "only Z logical operator is supported for now"
        self.apply_state_prep(logical_op_type)
        self.c = self.c.without_noise()
        self.c.append("TICK")
        for cycle_i in range(self.n_cycles):
            self.apply_all_checks()
            self.apply_all_detectors()
            self.c.append("TICK")

        logger.debug(f"Circuit after parity checks:\n{self.c}")
        logger.debug(f"Number of measurements: {self.c.num_measurements}")
        self.apply_meas_and_record_abs_ids(f"M{logical_op_type}", self.all_dat_uids)
        self.apply_detectors_of_final_cycle(logical_op_type)
        self.apply_observables(logical_op_type)

    def apply_all_checks(self):
        """Default implementation of applying all checks of one cycle. Assume we can apply checks by multiple passes."""
        assert self.se_rst is not None, "This simulator requires syndrome extraction result"
        for pass_i in range(len(self.se_rst.one_pass_rsts)):
            op_rst = self.se_rst.one_pass_rsts[pass_i]
            self._apply_checks_by_pass(op_rst)
            measured_chk_uids = self._measure_checks_if_done()
            logger.debug(f"measured_chk_uids in apply_all_checks: {len(measured_chk_uids)}")

        for chk_uid in self._chk_uid_to_done_acts:
            assert len(self._chk_uid_to_done_acts[chk_uid]) == 0

    def apply_all_detectors(self):
        for chk_type in ["X", "Z"]:
            self.apply_detectors_of_one_type(chk_type)

    def apply_detectors_of_one_type(self, chk_type: str):
        logger.debug(f"Applying detectors of type {chk_type}, num_measurements: {self.c.num_measurements}")
        chk_uids = self.select_uids(chk_type)
        for _, chk_uid in enumerate(chk_uids):
            prev_meas_idx = self._uid_to_prev_meas_abs_idx[chk_uid]
            curr_meas_idx = self._uid_to_curr_meas_abs_idx[chk_uid]
            assert prev_meas_idx >= 0 and prev_meas_idx < self.c.num_measurements
            assert curr_meas_idx >= 0 and curr_meas_idx < self.c.num_measurements
            logger.debug(f"Detector {chk_uid}: {prev_meas_idx=}, {curr_meas_idx=}")
            prev_meas_rel_idx = self.meas_abs_id_to_rel_id(prev_meas_idx)
            curr_meas_rel_idx = self.meas_abs_id_to_rel_id(curr_meas_idx)
            logger.debug(f"Detector {chk_uid}: {prev_meas_rel_idx=}, {curr_meas_rel_idx=}")
            # annotation is used to record the (row, col, round_id) of the detector
            # annotation = (*self._UID_TO_COORD[chk_uid], 0)
            annotation = None
            self.c.append(
                "DETECTOR",
                [stim.target_rec(prev_meas_rel_idx), stim.target_rec(curr_meas_rel_idx)],
                annotation,  # type: ignore
            )

    def apply_observables(self, logical_ob_type: str):
        """Apply OBSERVABLE_INCLUDE to measure the logical operators.

        Each logical operator is a (n,) binary vector, then the support of the logical operator
        is the set {i | logical[i] == 1}.
        We will apply OBSERVABLE_INCLUDE to the support of the logical operator.

        Args:
            logical_ob_type (str): logical operator type, "X" or "Z".
        """

        logical_supps = self.code.get_logical_supports(logical_ob_type)
        assert len(logical_supps) == self.code.k, f"length of logicals is not {self.code.k}"
        for logical_id, supp_uids in enumerate(logical_supps):
            meas_rel_ids_of_supp = [
                self.meas_abs_id_to_rel_id(self._uid_to_curr_meas_abs_idx[uid]) for uid in supp_uids
            ]
            self.c.append(
                "OBSERVABLE_INCLUDE", [stim.target_rec(rel_id) for rel_id in meas_rel_ids_of_supp], logical_id
            )  # type: ignore

    def apply_meas_and_record_abs_ids(self, meas_gate: str, uids: list[int]):
        assert meas_gate in ["M", "MR", "MX", "MZ"]
        prev_n_meas = self.c.num_measurements
        meas_basis_type = "X" if meas_gate == "MX" else "Z"
        self.backend.apply_flip_before_meas(self.c, uids, meas_basis_type)
        self.c.append(meas_gate, uids)  # type: ignore
        for i, uid in enumerate(uids):
            self._uid_to_prev_meas_abs_idx[uid] = self._uid_to_curr_meas_abs_idx[uid]
            self._uid_to_curr_meas_abs_idx[uid] = prev_n_meas + i

    def apply_detectors_of_final_cycle(self, logical_op_type: str):
        chk_uids = self.select_uids(logical_op_type)
        mat = self.code.Hx if logical_op_type == "X" else self.code.Hz
        for chk_uid, row in zip(chk_uids, mat):
            dat_uids = self.get_all_acting_dat_uids(logical_op_type, chk_uid)
            assert len(dat_uids) == np.sum(row), (
                f"len(dat_uids) {len(dat_uids)} != np.sum(row) {np.sum(row)}, {self.code.Hx.shape=}, {self.code.Hz.shape=}"
            )
            rel_ids = [
                self.meas_abs_id_to_rel_id(self._uid_to_curr_meas_abs_idx[uid]) for uid in dat_uids + [chk_uid]
            ]
            self.c.append("DETECTOR", [stim.target_rec(rel_id) for rel_id in rel_ids])  # type: ignore

    def _measure_checks_if_done(self, trgt_chk_type: str | None = None) -> list[int]:
        """Measure checks if all the interactions of a check are done.
        If trgt_chk_type is provided, only measure checks of the given type.

        Returns:
            list[int]: the uids of the measured checks
        """
        to_measure_chk_uids: list[int] = []
        extra_H_uids: list[int] = []
        X_CHKS: set[int] = set(self.select_uids("X"))
        for chk_uid in self._CHK_UID_TO_ACTS_TOTAL:
            chk_type = "X" if chk_uid in X_CHKS else "Z"
            if trgt_chk_type is not None and chk_type != trgt_chk_type:
                continue
            if self._CHK_UID_TO_ACTS_TOTAL[chk_uid] == len(self._chk_uid_to_done_acts[chk_uid]):
                to_measure_chk_uids.append(chk_uid)
                if chk_type == "X":
                    extra_H_uids.append(chk_uid)
                self._chk_uid_to_done_acts[chk_uid] = []  # reset after measurement
            elif self._CHK_UID_TO_ACTS_TOTAL[chk_uid] < len(self._chk_uid_to_done_acts[chk_uid]):
                raise ValueError(
                    f"chk_uid {chk_uid} only has {self._CHK_UID_TO_ACTS_TOTAL[chk_uid]} interactions but {len(self._chk_uid_to_done_acts[chk_uid])} are done"
                )

        if len(extra_H_uids) > 0:
            self.c.append("H", extra_H_uids)  # type: ignore
            self.backend.apply_depol1_err(self.c, extra_H_uids)

        if len(to_measure_chk_uids) > 0:
            self.apply_meas_and_record_abs_ids("M", to_measure_chk_uids)
            self.c.append("R", to_measure_chk_uids)  # type: ignore
        return to_measure_chk_uids

    def _apply_checks_by_pass(self, op_rst: OnePassResult):
        """Apply checks according to the pass result. Assume all the checks will be completed in the pass.
        Iterate over all rounds in the pass result and apply the interactions in each round.
        Does not measure checks in this function.
        """
        for round_i, acts in enumerate(op_rst.round_acts):
            uid_pairs: list[tuple[int, int]] = []
            chk_types: list[str] = []
            non_idle_dat_uids: set[int] = set()  # data qubits that are not idle
            non_idle_chk_uids: set[int] = set()  # check qubits that are not idle

            # initialize the checks, and record the CNOTs
            chk_uids_to_init: list[int] = []
            chk_uids_to_apply_H: list[int] = []
            for act in acts:
                chk_uid = self._COORD_TO_UID[act.src_coord]
                chk_type = act.src_qtype
                assert chk_type in ["Z", "X"], f"chk_type {chk_type} should be Z or X"
                dat_uid = self._COORD_TO_UID[act.dst_coord]
                non_idle_dat_uids.add(dat_uid)
                non_idle_chk_uids.add(chk_uid)

                # lazy initialization of the check
                if len(self._chk_uid_to_done_acts[chk_uid]) == 0:
                    chk_uids_to_init.append(chk_uid)
                    if chk_type == "X":
                        chk_uids_to_apply_H.append(chk_uid)
                    # # initialize the check TODO: might reset it twice after measurement but it's ok
                    #     self.c.append("H", [chk_uid])  # type: ignore
                    # # state prep error for both X and Z checks

                if chk_type == "X":  # chk as ctrl
                    uid_pairs.append((chk_uid, dat_uid))
                else:  # data as ctrl
                    uid_pairs.append((dat_uid, chk_uid))
                chk_types.append(chk_type)

                # record done action
                self._chk_uid_to_done_acts[chk_uid].append(act)
                assert len(self._chk_uid_to_done_acts[chk_uid]) <= self._CHK_UID_TO_ACTS_TOTAL[chk_uid], (
                    f"chk_uid {chk_uid} has {self._CHK_UID_TO_ACTS_TOTAL[chk_uid]} interactions but {len(self._chk_uid_to_done_acts[chk_uid])} are done"
                )

            # initialize the check
            if len(chk_uids_to_init) > 0:
                self.c.append("R", chk_uids_to_init)  # type: ignore
                self.backend.apply_depol1_err(self.c, chk_uids_to_init)
            if len(chk_uids_to_apply_H) > 0:
                self.c.append("H", chk_uids_to_apply_H)  # type: ignore

            # apply idle error for all data qubits and initialized check qubits
            dur = op_rst.round_acts[round_i][0].dur  # duration in unit of n_BS of one-way
            assert np.all(np.array([act.dur for act in acts]) == dur), (
                "all acts in the same round should have the same duration in unit of n_BS"
            )

            # apply decoherence error for idling data qubits
            idle_dat_uids = set(self.all_dat_uids) - non_idle_dat_uids
            if len(idle_dat_uids) > 0:
                self.backend.apply_effective_idle_err(self.c, list(idle_dat_uids), dur)

            # apply decoherence error for initialized but idle check qubits
            inited_chk_uids = set(
                [_chk_uid for _chk_uid, _acts in self._chk_uid_to_done_acts.items() if len(_acts) > 0]
            )
            idle_chk_uids = inited_chk_uids - non_idle_chk_uids
            if len(idle_chk_uids) > 0:
                self.backend.apply_effective_idle_err(self.c, list(idle_chk_uids), dur)

            # apply CNOTs and depolarizing errors
            self.c.append("CNOT", list(itertools.chain(*uid_pairs)))  # type: ignore
            for uid_pair, chk_type in zip(uid_pairs, chk_types):
                assert len(uid_pair) == 2
                if chk_type == "Z":
                    uid_pair = (uid_pair[1], uid_pair[0])
                act = self._UID_PAIR_TO_ACT[uid_pair]  # the dur is no longer valid
                self.backend.apply_depol2_err(self.c, uid_pair, act.dist, dur)

    # -------------------------------- helper functions ------------------------------- #
    @property
    @abstractmethod
    def all_uids(self) -> list[int]:
        raise NotImplementedError()

    @property
    @abstractmethod
    def all_dat_uids(self) -> list[int]:
        raise NotImplementedError()

    @property
    @abstractmethod
    def all_chk_uids(self) -> list[int]:
        raise NotImplementedError()

    @abstractmethod
    def select_uids(self, qtype: str) -> list[int]:
        raise NotImplementedError()

    @abstractmethod
    def get_all_acting_dat_uids(self, chk_type: str, chk_uid: int) -> list[int]:
        raise NotImplementedError()

    def meas_abs_id_to_rel_id(self, meas_abs_id: int) -> int:
        return meas_abs_id - self.c.num_measurements

    def assert_all_measurements_zero(self):
        """Assert that all measurements in the most recent round are 0."""
        sampler = self.c.compile_sampler()
        # sample 1000 times
        measurements = sampler.sample(1000)[0]
        assert np.all(measurements == 0), f"Not all measurements are 0: {measurements}"
