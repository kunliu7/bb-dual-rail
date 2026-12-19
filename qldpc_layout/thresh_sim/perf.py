"""Construct the historical routed Z-memory experiment for Fig. 14."""

import stim

from ..bb.layouts.ball import BallLayout
from ..bb.routers.torus_xy import TorusXYRouter
from ..code import BBCode
from .backends import SWSv2Backend, SWSwoDetv2Backend
from .routed import RoutedThreshSim


def get_synd_extract_circ(
    n: int,
    code_type: str,
    sim_type: str,
    layout_type: str,
    router_type: str,
    backend: SWSv2Backend | SWSwoDetv2Backend,
    cx_order: str,
) -> stim.Circuit:
    """Require the actual Fig. 14 routing profile, including the layout selection."""
    if (n, code_type, sim_type, layout_type, router_type, cx_order) != (
        18,
        "bb",
        "routed",
        "ball",
        "torus_xy",
        "til",
    ):
        raise ValueError("Expected the [[18,4,4]] Ball layout with two-interleaved torus XY routing")
    if not isinstance(backend, (SWSv2Backend, SWSwoDetv2Backend)):
        raise ValueError("Fig. 14 uses the v2 models only")
    code = BBCode.from_n(n)
    layout = BallLayout(code)
    layout.build(selection="minimax")
    schedule = TorusXYRouter(layout).sim_syndrome_extraction_two_interleaved()
    simulator = RoutedThreshSim(code, layout, 4, se_rst=schedule, backend=backend)
    simulator.build_circ("Z")
    return simulator.c
