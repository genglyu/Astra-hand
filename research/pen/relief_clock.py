"""Clocked replay of the 1 kHz command path on ordinary Linux processes."""

import argparse
import json
import multiprocessing as mp
import os
import platform
import sys
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter_ns, sleep

import numpy as np
from relief_replay import (
    EDGE,
    FRAME,
    LAG,
    WINDOW,
    check_inputs,
    correction,
    digest,
    runtime,
)

NS = 1_000_000
RAW_LAG = 15
SPIN_NS = 120_000
MODES = ("serial", "parallel")


def wait_until(target):
    now = perf_counter_ns()
    if now + SPIN_NS < target:
        sleep((target - now - SPIN_NS) / 1e9)
    while perf_counter_ns() < target:
        pass
    return perf_counter_ns()


def process_info():
    return {
        "nice": os.getpriority(os.PRIO_PROCESS, 0),
        "affinity": sorted(os.sched_getaffinity(0)),
        "scheduler": os.sched_getscheduler(0),
    }


def camera(link, file, cpu):
    os.sched_setaffinity(0, {cpu})
    with np.load(file, allow_pickle=False) as z:
        rgb, direction = z["near_rgb"], int(z["direction"])
        exposure = z["exposure_ms"]
    link.send(("ready", process_info()))
    anchor = link.recv()
    for i in range(len(rgb)):
        start = wait_until(anchor + (int(exposure[i]) + RAW_LAG) * NS)
        _, ends = runtime.frame(rgb[i], direction)
        link.send((i, start, perf_counter_ns(), ends))
    link.close()


@contextmanager
def worker(file, cpu):
    if cpu is None:
        yield None, None
        return
    context = mp.get_context("spawn")
    parent, child = context.Pipe()
    process = context.Process(target=camera, args=(child, file, cpu))
    process.start()
    child.close()
    try:
        if not parent.poll(30):
            raise RuntimeError("Camera worker failed to initialize")
        ready, info = parent.recv()
        if ready != "ready" or info["affinity"] != [cpu]:
            raise RuntimeError("Camera worker has unexpected CPU affinity")
        yield parent, info
    finally:
        parent.close()
        process.join(3)
        if process.is_alive():
            process.terminate()
            process.join()
    if process.exitcode:
        raise RuntimeError(f"Camera worker exited with {process.exitcode}")


def run(samples, weights, link):
    delay, excess = correction.opening_delay(
        samples["opening_request"], samples["opening_angles"]
    )
    ctrl = correction.CalibratedStream(
        weights["actor"], None, weights["observer"], "relieve", excess
    )
    direction = int(samples["direction"])
    commands = np.empty_like(samples["angles"])
    path = np.empty((WINDOW, 2), dtype=np.int64)
    camera_path = np.empty((WINDOW // FRAME, 2), dtype=np.int64)
    anchor = perf_counter_ns() + 100 * NS
    if link is not None:
        link.send(anchor)
    for t in range(WINDOW):
        target = anchor + t * NS
        wake = wait_until(target)
        if t % FRAME == 0:
            j = t // FRAME
            if link is None:
                at = perf_counter_ns()
                _, ends = runtime.frame(samples["near_rgb"][j], direction)
                done = perf_counter_ns()
            else:
                i, at, done, ends = link.recv()
                if i != j:
                    raise RuntimeError("Unexpected exposure order")
            camera_path[j] = (at - target, done - target)
            ctrl.image(int(samples["exposure_ms"][j]), t, ends)
        action = ctrl.update(t, samples["angles"][t])
        commands[t] = weights["cal"]["probe"] if action is None else action
        path[t] = (wake - target, perf_counter_ns() - target)
    forecast = ctrl.horizon.report()
    info = ctrl.info()
    results = {
        "response": [delay, excess],
        "commands": commands,
        "state": [ctrl.start, ctrl.estimate],
        "calibration": [info[k] for k in ("advance_ms", "relief_mrad", "relief_ms")],
        "forecast": [forecast[k] for k in (*runtime.FORECAST, "approved")],
    }
    return results, path, camera_path


def stats(path, frames, mode):
    assert np.all(path[:, 0] >= 0) and np.all(path[:, 1] >= path[:, 0])
    assert np.all(frames[:, 1] >= frames[:, 0])
    assert np.all(frames[:, 0] >= (0 if mode == "serial" else RAW_LAG - LAG) * NS)
    d = path[:, 1]
    rgb = d[::FRAME]
    return {
        "n": len(path),
        "frame_slots": len(rgb),
        "start_p99_us": float(np.quantile(path[:, 0], 0.99)) / 1000,
        "image_done_p99_us": float(np.quantile(frames[:, 1], 0.99)) / 1000,
        "image_done_after_target": int(np.sum(frames[:, 1] > 0)),
        "ready_p50_us": float(np.median(d)) / 1000,
        "ready_p99_us": float(np.quantile(d, 0.99)) / 1000,
        "ready_max_us": float(np.max(d)) / 1000,
        "rgb_ready_p99_us": float(np.quantile(rgb, 0.99)) / 1000,
        "rgb_missed": int(np.sum(rgb > NS)),
        "all_missed": int(np.sum(d > NS)),
    }


def host_snapshot():
    return {"time_utc": datetime.now(UTC).isoformat(), "load_1_5_15": os.getloadavg()}


def benchmark(folder, output=None):
    output = folder if output is None else output
    output.mkdir(parents=True, exist_ok=True)
    config = json.loads((folder / "manifest.json").read_text())
    assert config["batch"] == "response" and len(config["archives"]) == 10
    cpus = sorted(os.sched_getaffinity(0))[:2]
    if len(cpus) != 2:
        raise ValueError("Make two CPU cores available")
    os.sched_setaffinity(0, {cpus[0]})
    weights = {k: runtime.load(EDGE, k + ".npz") for k in ("actor", "observer", "cal")}
    receipt = json.loads((folder / "receipt.json").read_text())
    assert receipt["manifest_sha256"] == digest(folder / "manifest.json")
    assert all(
        digest(EDGE / name) == value
        for name, value in receipt["deployed_sha256"].items()
    )
    assert digest(Path(correction.__file__)) == receipt["pass_delay_sha256"]
    record = {
        "platform": platform.machine(),
        "logical_cores": os.cpu_count(),
        "start": host_snapshot(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "cpus": cpus,
        "control_process": process_info(),
        "camera_processes": [],
        "nice": os.getpriority(os.PRIO_PROCESS, 0),
        "manifest_sha256": receipt["manifest_sha256"],
        "raw_after_ms": RAW_LAG,
        "accepted_after_ms": LAG,
        "spin_us": SPIN_NS // 1000,
        "rows": [],
    }
    traces = {}
    for n, item in enumerate(config["archives"]):
        assert item["status"] == "first_spin"
        file = folder / f"sensors_{n}.npz"
        assert digest(file) == item["sensors_sha256"]
        samples = runtime.load(folder, file.name)
        check_inputs(samples)
        for mode in MODES[:: 1 if n % 2 == 0 else -1]:
            with worker(file, cpus[1] if mode == "parallel" else None) as (link, info):
                if info is not None:
                    record["camera_processes"].append({"id": item["id"], **info})
                results, path, frames = run(samples, weights, link)
            key = f"{mode}_{n}"
            traces[key + "_control"] = path
            traces[key + "_camera"] = frames
            reference = folder / f"expected_{n}.npz"
            assert digest(reference) == item["expected_sha256"]
            expected = runtime.load(folder, reference.name)
            assert expected.keys() == results.keys()
            err = max(float(np.abs(results[k] - expected[k]).max()) for k in results)
            assert err <= 1e-10
            metrics = stats(path, frames, mode)
            record["rows"].append(
                {"id": item["id"], "mode": mode, "max_abs": err, **metrics}
            )
            print(item["id"], mode, metrics["all_missed"], "missed", flush=True)
    for mode in MODES:
        p, f = (
            np.concatenate(
                [traces[f"{mode}_{n}_{suffix}"] for n in range(len(config["archives"]))]
            )
            for suffix in ("control", "camera")
        )
        record[mode] = stats(p, f, mode)
        print(mode, record[mode])
    assert {"torch", "mujoco", "scipy"}.isdisjoint(sys.modules)
    record["end"] = host_snapshot()
    path = output / "clock.npz"
    np.savez_compressed(path, **traces)
    record["traces_sha256"] = digest(path)
    (output / "clock.json").write_text(
        json.dumps(record, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Replay verification must be enabled")
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    benchmark(args.folder, args.out)
