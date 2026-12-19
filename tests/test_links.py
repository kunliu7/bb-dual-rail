import itertools

from qldpc_layout.bb.layouts.nearest_neighbor import NearestNeighborLayout
from qldpc_layout.bb.routers.torus_xy import TorusXYRouter
from qldpc_layout.code import BBCode


def test_act_types():
    code = BBCode.from_n(144)
    layout = NearestNeighborLayout(code)
    layout.build()
    router = TorusXYRouter(layout)
    cx_types_lst = router.get_cx_orders_for_two_interleaved()
    n_nn = (2 * code.l - 1) * 2 * code.m + (2 * code.m - 1) * code.l * 2
    cnt_toric_links = 0
    cnt_nn = 0
    for cx_types in cx_types_lst:
        round_acts = router.decompose(cx_types)
        total_acts = list(itertools.chain(*round_acts))
        stat = router.get_boundary_stats(total_acts)
        for key, acts in stat.items():
            if "I" in key and key[2] == 1 and set(key[:2]) != {"I"}:
                cnt_toric_links += len(acts)
            elif set(key[:2]) == {"I"} and key[2] == 1:
                cnt_nn += len(acts)
            elif set(key[:2]) != {"I"} and key[2] > 1:
                continue
            else:
                assert set(key[:2]) == {"I"}

    assert cnt_toric_links == 2 * code.l + 2 * code.m
    assert cnt_nn == n_nn
