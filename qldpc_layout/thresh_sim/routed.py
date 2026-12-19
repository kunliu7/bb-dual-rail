from ..action import Action
from ..bb.layouts.base_bb_layout import BaseBBLayout
from ..bb.routers.base_bb_router import OnePassResult, SyndromeExtractionResult
from ..code import BBCode
from .backends import BaseBackend
from .bb_sim import BBThreshSim


class RoutedThreshSim(BBThreshSim):
    """Construct a memory experiment using the routed syndrome extraction schedule."""

    def __init__(
        self,
        code: BBCode,
        layout: BaseBBLayout,
        n_cycles: int,
        backend: BaseBackend,
        se_rst: SyndromeExtractionResult,
    ):
        super().__init__(code, layout, n_cycles, backend, se_rst)

    def _check_all_acts_have_same_qtypes(self, acts: list[Action]):
        src_qtype = acts[0].src_qtype
        dst_qtype = acts[0].dst_qtype
        for act in acts:
            assert act.src_qtype == src_qtype and act.dst_qtype == dst_qtype, (
                "all acts should be of the same type"
            )

    def _get_involved_chk_uids(self, op_rst: OnePassResult) -> list[int]:
        chk_uids: list[int] = []
        for round_acts in op_rst.round_acts:
            for act in round_acts:
                chk_uids.append(self._COORD_TO_UID[act.src_coord])
        return chk_uids
