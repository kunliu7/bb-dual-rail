"""Recompute the numerical inputs and check them against the release records."""

from collections import defaultdict

import numpy as np
import sinter
import stim

from qldpc_layout.bb.layouts.ball import BallLayout
from qldpc_layout.bb.routers.torus_xy import TorusXYRouter
from qldpc_layout.code import BBCode
from qldpc_layout.thresh_sim.backends import get_SWS_backend_with_replace
from qldpc_layout.thresh_sim.perf import get_synd_extract_circ

from . import DATA, REFERENCE, ROOT, hardware, read_csv, read_json, require, routing, save_json, sha256


def close(actual, expected, field):
    if isinstance(expected, dict):
        require(actual.keys() == expected.keys(), field)
        for key, value in expected.items():
            close(actual[key], value, field + "." + key)
    elif isinstance(expected, list) and expected and isinstance(expected[0], dict):
        for index, (a, e) in enumerate(zip(actual, expected, strict=True)):
            close(a, e, f"{field}[{index}]")
    else:
        np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-13, err_msg=field)


def aggregate(points):
    totals = defaultdict(lambda: np.zeros(4))
    ids = {p["id"]: p["historical_strong_id"] for p in points}
    batches = read_csv(DATA / "batches.csv")
    require(len(batches) == 4416, "Missing batches")
    for batch in batches:
        name = batch["task_id"]
        require(ids[name] == batch["strong_id"], name)
        totals[name] += np.array([float(batch[k]) for k in ("shots", "errors", "discards", "seconds")])
    require(set(totals) == set(ids) and sum(v[0] for v in totals.values()) == 200000, "Incomplete campaign")
    return totals


def detector_model(circuit):
    # Sinter 1.14 first attempts a graphlike decomposition, then relaxes it.
    try:
        return circuit.detector_error_model(decompose_errors=True, approximate_disjoint_errors=True)
    except ValueError:
        return circuit.detector_error_model(approximate_disjoint_errors=True)


def check_circuit(point, gate, out):
    name = point["id"]
    md = point["task_json_metadata"]
    circuit = get_synd_extract_circ(
        md["n"], md["code_type"], md["sim_type"], md["layout_type"], md["router_type"], gate, md["cx_order"]
    )
    # Worker transfer rounded Stim probabilities through text before DEM generation.
    circuit = stim.Circuit(str(circuit))
    dem = detector_model(circuit)
    ordered = {
        key: md[key]
        for key in ("n", "a", "b", "code_type", "router_type", "layout_type", "cx_order", "sim_type")
    }
    ordered.update(gate.to_dict())
    require(ordered == md, name + " metadata")
    task = sinter.Task(
        circuit=circuit, detector_error_model=dem, decoder=point["decoder"], json_metadata=ordered
    )
    require(task.strong_id() == point["historical_strong_id"], name + " strong ID")
    for suffix, obj, field in [("stim", circuit, "circuit_sha256"), ("dem", dem, "dem_sha256")]:
        path = out / f"{name}.{suffix}"
        path.write_text(str(obj) + "\n")
        require(sha256(path) == point[field] == sha256(REFERENCE / "circuits" / path.name), path.name)
    require(
        circuit.num_detectors == point["detectors"] and circuit.num_observables == point["observables"], name
    )
    dets, obs = (
        circuit.without_noise().compile_detector_sampler(seed=20261117).sample(32, separate_observables=True)
    )
    require(not np.any(dets) and not np.any(obs), name + " noiseless test")
    # Diagnostic only. The archived circuits retain these measurement-basis errors.
    filtered = stim.Circuit()
    removed = 0
    for i, op in enumerate(circuit):
        if op.name == "Z_ERROR" and op.gate_args_copy() == [0.00023]:
            require(circuit[i + 1].name == "M" and circuit[i + 1].targets_copy() == op.targets_copy(), name)
            removed += len(op.targets_copy())
        else:
            filtered.append(op)
    require(removed == 90 and str(detector_model(filtered)) == str(dem), name + " measurement diagnostic")
    return task.strong_id()


def memory(out, scan):
    points = read_json(REFERENCE / "tasks.json")
    totals = aggregate(points)
    rows = {r["task_id"]: r for r in read_csv(DATA / "fig14-parameters.csv")}
    require(len(points) == len(totals) == len(rows) == 20, "Expected 20 tasks")
    circuit_dir = out / "circuits"
    circuit_dir.mkdir()
    layout = BallLayout(BBCode.from_n(18))
    layout.build()
    schedule = TorusXYRouter(layout).sim_syndrome_extraction_two_interleaved()
    longest = max(d for step in schedule.one_pass_rsts for d in step.round_max_duration_cnot)
    results = {}
    for point in points:
        name = point["id"]
        row = rows[name]
        md = point["task_json_metadata"]
        index = int(row["fig13_index"])
        a, b, _ = scan["sampled_points"][-1 - index]
        require((round(a, 2), round(b, 2)) == (md["a"], md["b"]), name + " paired hardware point")
        require(point["model"] in ("swsv2", "sws_wodetv2") and name == f"{point['model']}_{index:02d}", name)
        gate = get_SWS_backend_with_replace(point["model"], md["a"], md["b"])
        require(point["memory_basis"] == "Z" and point["n_cycles"] == 4 and md["n"] == 18, name)
        require(row["strong_id"] == point["historical_strong_id"], name)
        shots, errors, discards, seconds = totals[name]
        for key, value in zip(("shots", "errors", "discards"), (shots, errors, discards)):
            require(point[key] == value == int(row[key]), name + " " + key)
        p = errors / shots
        calculated = dict(
            T1_cav_ms=md["a"],
            inv_t_swap_per_us=md["b"],
            t_swap_us=gate.t_SWAP,
            t_det_us=md.get("t_det", 0),
            e_det=md.get("e_det", 0),
            erasure_detection=int(point["model"] == "swsv2"),
            r_plot=point["r_max"],
            r_schedule=longest,
            p2q_plot=gate.get_p_CNOT_effective(5),
            p2q_same_model_at_r_schedule=gate.get_p_CNOT_effective(longest),
            P_block_4Z=p,
            p_L_paper=p / 4,
            epsilon_k_paper=1 - (1 - p / 4) ** 0.25,
        )
        close(calculated, {k: float(row[k]) for k in calculated}, name)
        # The aggregate and batch CSVs rounded Sinter runtime independently.
        results[name] = dict(
            batch_seconds=seconds,
            summary_seconds=float(row["sinter_seconds"]),
            strong_id=check_circuit(point, gate, circuit_dir),
            **calculated,
        )
    return results


def verify(out, replay_decoder, workers):
    for line in (REFERENCE / "SHA256SUMS").read_text().splitlines():
        expected, relative = line.split("  ", 1)
        require(sha256(ROOT / relative) == expected, "Checksum mismatch for " + relative)
    print("Release data checksums matched.", flush=True)
    routes, grids = routing.recompute()
    require(grids == read_json(REFERENCE / "fig10-torus.json"), "Fig. 10 torus layouts")
    tables = {
        "routing": routes,
        "fig8-ranges": routing.geometry(),
        "fig11-gates": hardware.comparison(),
        "fig12-errors": hardware.breakdown(),
        "fig13-scan": hardware.scan(),
        "fig14-annotations": hardware.annotations(),
    }
    for name, data in tables.items():
        close(data, read_json(DATA / (name + ".json")), name)
        save_json(out / (name + ".json"), data)
    print("Geometry, schedules, gate models and the paired scan matched.", flush=True)
    results = memory(out, tables["fig13-scan"])
    report = dict(tasks=results, counts_checked=True, measurement_diagnostic=True, noiseless_shots_per_task=32)
    print(
        "20 task IDs, 40 circuit and DEM files, noiseless checks and 200,000 archived shots matched.",
        flush=True,
    )
    if replay_decoder:
        from .sampling import replay

        report["decoder_fixtures"] = replay(workers)
    save_json(out / "report.json", report)
