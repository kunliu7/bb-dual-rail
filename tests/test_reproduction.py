"""Published boundaries between historical routing, modeling, and statistics."""

import numpy as np
import pytest

from paper import DATA, REFERENCE, hardware, read_csv, read_json, routing, verify
from qldpc_layout.bb.layouts.ball import BallLayout
from qldpc_layout.code import BBCode
from qldpc_layout.tables import lattice_grid
from qldpc_layout.thresh_sim.backends import get_SWS_backend_with_replace


def test_gross_timing_and_geometry():
    counts, duration = routing.gross()
    assert counts == [72, 144, 144, 144, 144, 144, 72]
    assert duration == pytest.approx(35.3)
    layout = BallLayout(BBCode.from_n(144))
    layout.build()
    assert layout.check_invariant_structure_and_max_toric_distance(1) == 5
    _, t = routing.schedule(layout, routing.TorusXYRouter, hardware.sws_duration)
    assert t == pytest.approx(32.9)
    with pytest.raises(ValueError):
        layout.build(selection="other")


def test_lattice_inputs():
    for n in (18, 72, 90, 108, 144, 288):
        grid = lattice_grid(n)
        assert grid.size == len(set(grid.flat)) == 2 * n
    with pytest.raises(ValueError):
        lattice_grid(360)


def test_hardware_tables():
    for name, compute in [
        ("fig11-gates", hardware.comparison),
        ("fig12-errors", hardware.breakdown),
        ("fig13-scan", hardware.scan),
        ("fig14-annotations", hardware.annotations),
    ]:
        verify.close(compute(), read_json(DATA / (name + ".json")), name)
    with pytest.raises(ValueError):
        get_SWS_backend_with_replace("sws", 0.5, 5)


def test_counts_and_normalization():
    points = read_json(REFERENCE / "tasks.json")
    totals = verify.aggregate(points)
    assert sum(x[0] for x in totals.values()) == 200000
    rows = read_csv(DATA / "fig14-parameters.csv")
    for row in rows:
        shots, errors, discards, _ = totals[row["task_id"]]
        assert (shots, errors, discards) == tuple(int(row[k]) for k in ["shots", "errors", "discards"])
        assert float(row["epsilon_k_paper"]) == pytest.approx(1 - (1 - errors / shots / 4) ** 0.25)
    assert float(rows[0]["epsilon_k_paper"]) == pytest.approx(0.03061493653495)


@pytest.mark.parametrize("index", [0, 10])
def test_z_memory_inputs(index, tmp_path):
    point = read_json(REFERENCE / "tasks.json")[index]
    gate = get_SWS_backend_with_replace(point["model"], 0.5, 5)
    assert verify.check_circuit(point, gate, tmp_path) == point["historical_strong_id"]


def test_figure_contracts():
    from paper import plots

    with plots.plt.rc_context():
        fig = plots.fig12()
        assert [len(ax.patches) for ax in fig.axes] == [44, 33]
        plots.plt.close(fig)
        fig = plots.fig14()
        ax = fig.axes[0]
        points = np.vstack([s.get_offsets() for s in ax.collections])
        assert points.shape == (21, 2)
        np.testing.assert_allclose(points[-1], [0.021, 1 - (1 - 0.0891) ** 4])
        plots.plt.close(fig)
