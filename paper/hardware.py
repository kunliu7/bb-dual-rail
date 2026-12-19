"""Analytical calculations for Figs. 11–13 and the Fig. 14 fit domain."""

import numpy as np

from qldpc_layout.thresh_sim.backends import (
    SOTA_HW,
    SWSv2Backend,
    SWSwoDetv2Backend,
    get_SWS_backend_with_replace,
)

from .landscape import compute_steepest_descent_path, get_A_B_Z, sample_on_path

RANGES = range(1, 12)


def sws_duration(r, detection=True):
    """Duration shared by the Fig. 10 schedules and the Fig. 11 SWS curves."""
    h = SOTA_HW
    return 2 * h.t_SWAP * (r + 1) + h.t_SWS + (h.t_det if detection else 0)


def _sws(r, detection):
    # The analytical comparison used the entire SWS gate as coupler exposure.
    h = SOTA_HW
    duration = sws_duration(r, detection)
    control = (1 - np.exp(-(duration - h.t_SWS) / h.T1c)) + (1 - np.exp(-h.t_SWS / h.T1t))
    target = 1 - np.exp(-duration / h.T1c)
    residual = sum([2.8e-6, 0, 0.039e-2]) + sum([0.5e-6, 0, 0.0112e-2])
    return duration, control + target + residual + (h.e_det if detection else 0)


def _bosonic(r):
    h = SOTA_HW
    duration = 4 * (r * h.t_SWAP + h.t_CD)
    exposure = 2 * h.t_CD + (4 * r * h.t_SWAP + 2 * h.t_CD)
    px = (1 - np.exp(-duration / h.T1t)) / 4
    pz = (1 - np.exp(-exposure / h.T2t)) / 2 - px
    return duration, 2 * (px + px + pz) + (1 - np.exp(-duration / h.T1c))


def _transmon(r):
    h = SOTA_HW
    # The published transmon curve counts the two-qubit gate terms alone.
    return 4 * r * h.t_CX + 3 * h.t_CX_cross_layer, 4 * r * h.p_CX + 3 * h.p_CX_cross_layer


def comparison():
    results = {}
    for label, curve in [
        ("Transmon + iSWAP + CZ", _transmon),
        ("CV + DV", _bosonic),
        ("DRail + SWS", lambda r: _sws(r, False)),
        ("DRail + SWS + Erasure Detect", lambda r: _sws(r, True)),
    ]:
        durations, rates = zip(*(curve(r) for r in RANGES))
        results[label] = dict(duration_us=list(durations), p2q=list(rates))
    return results


def breakdown():
    results = {}
    for name, model in [("with_detection", SWSv2Backend), ("without_detection", SWSwoDetv2Backend)]:
        gate = model.get_SOTA_backend()
        parts = dict(residual=[gate._get_residual_pauli_sum(r) for r in RANGES])
        if name == "with_detection":
            parts["false_positive"] = [gate.e_det] * len(RANGES)
        parts["target_loss"] = [gate._get_p_photon_loss_of_trgt(r) for r in RANGES]
        parts["control_loss"] = [gate._get_p_photon_loss_of_ctrl(r) for r in RANGES]
        np.testing.assert_allclose(
            np.sum(list(parts.values()), axis=0),
            [gate.get_p_CNOT_effective(r) for r in RANGES],
            atol=1e-14,
            rtol=0,
        )
        results[name] = parts
    return results


def scan():
    def error(a, b):
        return get_SWS_backend_with_replace("sws_wodetv2", a, b).get_p_CNOT_effective(5)

    a, b, z = get_A_B_Z(0.45, 2.2, 50, 4.5, 6, 50, error)
    path = compute_steepest_descent_path(error, 0.5, 5, 0.45, 2.2, 4.5, 6, 0.001, 0.18, 1e-6)
    points = sample_on_path(path, multiple_of=0.0002, p_min=0.001, p_max=0.06)
    return dict(
        lifetime_ms=a[0].tolist(),
        swap_rate_per_us=b[:, 0].tolist(),
        p2q=z.tolist(),
        path=path,
        sampled_points=points,
    )


def annotations():
    # Original display coordinates. These are not the paired inputs to the circuits.
    a = [2.08, 1.91, 1.74, 1.56, 1.39, 1.21, 1.04, 0.86, 0.68, 0.50]
    b = [5.33, 5.28, 5.23, 5.18, 5.14, 5.10, 5.07, 5.04, 5.02, 5.00]
    result = {"lifetime_ms": a, "swap_rate_per_us": b}
    for name in ("sws_wodetv2", "swsv2"):
        result[name] = [get_SWS_backend_with_replace(name, x, y).get_p_CNOT_effective(5) for x, y in zip(a, b)]
    return result
