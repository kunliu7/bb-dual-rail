"""Routing implementations used by the QCE26 paper."""

from ..layouts.base_bb_layout import BaseBBLayout
from .base_bb_router import BaseBBRouter
from .torus_xy import TorusXYRouter
from .xy import XYRouter

ALL_ROUTERS = ["XY", "TorusXY"]


def get_router(layout: BaseBBLayout, router_name: str) -> BaseBBRouter:
    if router_name == "XY":
        return XYRouter(layout)
    if router_name == "TorusXY":
        return TorusXYRouter(layout)
    raise ValueError(f"Invalid router name: {router_name}")
