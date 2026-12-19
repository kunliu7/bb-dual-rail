"""Independent, fixed-budget BP+OSD runs on the published circuit inputs."""

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import sinter
import stim
from stimbposd import SinterDecoder_BPOSD

from . import FIXTURES, REFERENCE, read_json, require, save_json, sha256


def decoder(dem):
    return SinterDecoder_BPOSD(
        max_bp_iters=10000, bp_method="ms", osd_order=10, osd_method="osd_cs", ms_scaling_factor=0
    ).compile_decoder_for_dem(dem=dem)


def check_task(point, circuit, dem):
    require(point["decoder"] == "bposd-10000-ms-10-osd_cs-0", point["id"])
    task = sinter.Task(
        circuit=circuit,
        detector_error_model=dem,
        decoder=point["decoder"],
        json_metadata=point["task_json_metadata"],
    )
    require(task.strong_id() == point["historical_strong_id"], "Sinter ID differs for " + point["id"])


def inputs(point):
    prefix = REFERENCE / "circuits" / point["id"]
    circuit = stim.Circuit.from_file(prefix.with_suffix(".stim"))
    dem = stim.DetectorErrorModel.from_file(prefix.with_suffix(".dem"))
    check_task(point, circuit, dem)
    return circuit, dem


def run_case(job):
    point, seed, shots, out = job
    circuit, dem = inputs(point)
    sampler = circuit.compile_detector_sampler(seed=seed)
    dets, obs = sampler.sample(shots, separate_observables=True, bit_packed=True)
    pred = decoder(dem).decode_shots_bit_packed(bit_packed_detection_event_data=dets)
    require(pred.shape == obs.shape, point["id"])
    failed = np.any(pred != obs, axis=1)
    errors = int(failed.sum())
    name = point["id"]
    path = out / (name + ".npz")
    np.savez_compressed(path, detection_events=dets, observables=obs, predictions=pred, failed=failed)
    result = dict(
        id=name,
        seed=seed,
        shots=shots,
        errors=errors,
        block_failure=errors / shots,
        p_cycle_historical=errors / shots / 4,
        historical_errors=point["errors"],
        historical_shots=point["shots"],
        sample_sha256=sha256(path),
    )
    save_json(out / (name + ".json"), result)
    print(f"{name}  {errors}/{shots}", flush=True)
    return result


def sample(out, plan, workers, seed):
    points = read_json(REFERENCE / "tasks.json")
    if plan == "smoke":
        choices = [p for p in points if p["id"].endswith(("_00", "_04", "_09"))]
    else:
        choices = points
    jobs = [(p, seed + i, 32 if plan == "smoke" else p["shots"], out) for i, p in enumerate(choices)]
    save_json(
        out / "plan.json",
        dict(
            plan=plan,
            workers=workers,
            cases=[
                dict(id=p["id"], seed=s, shots=k, strong_id=p["historical_strong_id"]) for p, s, k, _ in jobs
            ],
        ),
    )
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        results = list(pool.map(run_case, jobs))
    save_json(out / "summary.json", results)


def replay_case(case):
    name = case["id"]
    point = next(p for p in read_json(REFERENCE / "tasks.json") if p["id"] == name)
    circuit, dem = inputs(point)
    path = FIXTURES / (name + ".npz")
    require(sha256(path) == case["sample_sha256"], name)
    with np.load(path, allow_pickle=False) as stored:
        dets = stored["detection_events"]
        obs = stored["observables"]
        expected = stored["predictions"]
        failed = np.any(expected != obs, axis=1)
        np.testing.assert_array_equal(failed, stored["failed"])
        require(len(dets) == case["shots"] and failed.sum() == case["errors"], name)
    # Decode stored events even when the CPU selects a different Stim SIMD path.
    pred = decoder(dem).decode_shots_bit_packed(bit_packed_detection_event_data=dets[:32])
    np.testing.assert_array_equal(pred, expected[:32], err_msg=name)
    drawn, truth = circuit.compile_detector_sampler(seed=case["seed"]).sample(
        case["shots"], separate_observables=True, bit_packed=True
    )
    exact = bool(np.array_equal(drawn, dets) and np.array_equal(truth, obs))
    return dict(id=name, predictions_checked=len(pred), shots=len(dets), identical_sample=exact)


def replay(workers):
    cases = read_json(FIXTURES / "cases.json")
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        results = list(pool.map(replay_case, cases))
    print("Decoder predictions matched:", sum(r["predictions_checked"] for r in results), flush=True)
    print(
        "Identical fixed-seed samples:",
        sum(r["identical_sample"] for r in results),
        "/",
        len(results),
        flush=True,
    )
    if not all(r["identical_sample"] for r in results):
        print("Fixed-seed draws differ. Check Stim version and CPU architecture.")
    return results
