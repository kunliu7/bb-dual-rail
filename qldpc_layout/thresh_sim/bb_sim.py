from typing import override

import numpy as np
import stim

from ..action import Action
from ..bb.layouts.base_bb_layout import BaseBBLayout
from ..bb.routers.base_bb_router import SyndromeExtractionResult
from ..code import BBCode
from .backends import BaseBackend
from .base_simulator import BaseSimulator


class BBThreshSim(BaseSimulator):
    """Circuit-level BB memory simulation.

    Three types of ids are used to describe all kinds of qubits in the simulator:
    1. (qubit type, qubit id): in BaseLayout.qubit_to_coord[qtype][qid].
    2. x_check_ids / z_check_ids & data_ids: correspond to rows & cols of the parity-check matrix, respectively.
    3. unique ids: in stim circuit, unique identifier for each qubit.
    """

    def __init__(
        self,
        code: BBCode,
        layout: BaseBBLayout,
        n_cycles: int,
        backend: BaseBackend,
        se_rst: SyndromeExtractionResult | None,  # provide length and duration
    ):
        """Build the routed syndrome extraction circuit.

        Args:
            code (BBCode): Bicycle bi-variate code
            layout (BaseLayout): Layout of the code
            n_cycles (int): Number of times to repeat the syndrome extraction circuit. Usually set to d of the code.
        """
        super().__init__(code, layout, n_cycles, backend, se_rst)
        self.code = code

        # capital letters are used as constants; will not changed after initialization
        # underscores are used as private variables
        # used when converting (qtype, qid) to uid
        self._QTYPE_TO_UID_SHIFT = {
            "L": 0,
            "R": self.code.lm,
            "X": self.code.dlm,
            "Z": self.code.dlm + self.code.lm,
        }

        # label for setting QUBIT_COORDS
        self._QTYPE_TO_QTYPE_ID = {"L": 0, "R": 1, "X": 2, "Z": 3}

        self._setup_action_related_info_by_se_rst()
        self.c = stim.Circuit()

    def _setup_action_related_info_by_se_rst(self):
        if self.se_rst is None:
            return {}
        self._UID_PAIR_TO_ACT: dict[tuple[int, int], Action] = {}
        self._CHK_UID_TO_ACTS_TOTAL: dict[int, int] = {chk_uid: 0 for chk_uid in self.all_chk_uids}
        for pass_i, op_rst in enumerate(self.se_rst.one_pass_rsts):
            for round_i, acts in enumerate(op_rst.round_acts):
                for act in acts:
                    assert act.dur > 0 and act.dist > 0, f"invalid action: {act.dur=}, {act.dist=}"
                    if act.src_qtype in ["L", "R"]:
                        act = act.reverse()
                    chk_uid = self.qtype_and_qid_to_uid(act.src_qtype, act.src_qid)
                    dat_uid = self.qtype_and_qid_to_uid(act.dst_qtype, act.dst_qid)
                    self._UID_PAIR_TO_ACT[(chk_uid, dat_uid)] = act
                    self._CHK_UID_TO_ACTS_TOTAL[chk_uid] += 1
        self._chk_uid_to_done_acts: dict[int, list[Action]] = {chk_uid: [] for chk_uid in self.all_chk_uids}

    # -------------------------------- helper functions ------------------------------- #
    @property
    @override
    def all_uids(self) -> list[int]:
        return list(range(4 * self.code.lm))

    @property
    @override
    def all_dat_uids(self) -> list[int]:
        uids = self.select_uids("L") + self.select_uids("R")
        assert np.all(np.array(uids) == np.arange(len(uids))), (
            f"for current uid assignment, the data uids should be consecutive from 0 to {self.code.lm - 1}"
        )
        return uids

    @property
    @override
    def all_chk_uids(self) -> list[int]:
        uids = self.select_uids("X") + self.select_uids("Z")
        assert np.all(
            np.array(uids) == self.code.dlm + np.arange(len(uids))
        ), f"for current uid assignment, the check uids should be consecutive from {self.code.dlm} to {
            self.code.lm - 1
        }"
        return uids

    @override
    def select_uids(self, qtype: str) -> list[int]:
        uids = [self._QTYPE_TO_UID_SHIFT[qtype] + qid for qid in range(self.code.lm)]
        assert len(uids) == self.code.lm, f"length of {qtype} uids is not {self.code.lm}"
        return uids

    @override
    def get_all_acting_dat_uids(self, chk_type: str, chk_uid: int) -> list[int]:
        qtype, qid = self.uid_to_qtype_and_qid(chk_uid)
        chk_label = self.code.qtype_and_qid_to_label(qtype, qid)
        dat_labels = self.code.connections[chk_label]
        dat_uids = []
        for dat_label in dat_labels:
            qtype, qid = self.code.label_to_qtype_and_qid(dat_label)
            dat_uids.append(self.qtype_and_qid_to_uid(qtype, qid))
        return dat_uids

    @override
    def qtype_and_qid_to_uid(self, qtype: str, qid: int) -> int:
        assert qid < self.code.lm, f"qid {qid} is out of range for {qtype}"
        return self._QTYPE_TO_UID_SHIFT[qtype] + qid

    def uid_to_qtype_and_qid(self, uid: int) -> tuple[str, int]:
        qtype = list(self._QTYPE_TO_UID_SHIFT.keys())[uid // self.code.lm]
        qid = uid - self._QTYPE_TO_UID_SHIFT[qtype]
        return qtype, qid
