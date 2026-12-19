"""Geometry for Figs. 8–9 and scheduled CNOTs for Fig. 10."""

from qldpc_layout.bb.layouts.ball import BallLayout
from qldpc_layout.bb.layouts.bipartite_matching import BipartiteMatchingLayout
from qldpc_layout.bb.layouts.nearest_neighbor import NearestNeighborLayout
from qldpc_layout.bb.routers.torus_xy import TorusXYRouter
from qldpc_layout.bb.routers.xy import XYRouter
from qldpc_layout.code import BBCode

from . import require
from .hardware import sws_duration


def schedule(layout, router, timing):
    result = router(layout).sim_syndrome_extraction_two_interleaved()
    counts = [len(group) for step in result.one_pass_rsts for group in step.round_acts]
    require(sum(counts) == 6 * layout.code.n, "Incomplete syndrome extraction")
    return counts, result.get_total_duration(timing)


def gross():
    layout = BallLayout(BBCode.from_n(144))
    layout.build(selection="last")
    return schedule(layout, TorusXYRouter, sws_duration)


def geometry():
    code = BBCode.from_n(144)
    fixed = NearestNeighborLayout(code)
    fixed.build()
    return {
        "fixed": sorted(d for d in fixed.get_geometric_dists(ord=2) if d > 1),
        "torus": sorted([2 * code.l - 1] * (2 * code.m) + [2 * code.m - 1] * (2 * code.l)),
    }


def recompute():
    rows, grids = [], {}
    timing = sws_duration
    for code in BBCode.get_all_codes():
        n = int(code.n)
        print(f"Checking n={n}", flush=True)
        fixed = NearestNeighborLayout(code)
        fixed.build()
        layout = BallLayout(code)
        layout.build(selection="minimax")
        distances = fixed.get_geometric_dists(ord=2)
        row = dict(
            n=n,
            fixed_long_couplers=sum(d > 1 for d in distances),
            torus_long_couplers=2 * (code.l + code.m),
            fixed_max_toric_l1=fixed.check_invariant_structure_and_max_toric_distance(1),
            ball_max_toric_l1=layout.check_invariant_structure_and_max_toric_distance(1),
            fixed_total_l2=sum(distances),
            ball_total_l2=sum(layout.get_geometric_dists(ord=2, is_torus=True)),
        )
        row["torus_minimax_counts"], row["torus_minimax_duration_us"] = schedule(layout, TorusXYRouter, timing)
        historical = BallLayout(code)
        historical.build(selection="last")
        row["torus_counts"], row["torus_duration_us"] = schedule(historical, TorusXYRouter, timing)
        if n <= 288:
            grids[str(n)] = [[f"{q.qubit_type}{q.qid}" for q in line] for line in historical.grid]
            lattice = BipartiteMatchingLayout(code)
            lattice.build()
            row["lattice_counts"], row["lattice_duration_us"] = schedule(lattice, XYRouter, timing)
        rows.append(row)
    return rows, grids
