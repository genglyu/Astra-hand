"""Build the joint-only C inference kit, test every action and benchmark the CPU."""

import argparse
import ctypes as ct
import hashlib
import json
import shutil
import subprocess
import time
import zipfile

import mujoco as mj
import numpy as np
from demo import OUT, charge, simulate
from edge import (
    BUNDLE,
    COLS,
    GATES,
    LAGS,
    MIXED,
    NOISE_F,
    NOISE_Q,
    Controller,
    apply_action,
    hold,
    load,
    predict,
)
from hand import ROOT, model

FILES = ("wave.c", "wave.h", "example.c", "README.md")


def emit(handle, kind, name, rows, external=False):
    handle.write(("" if external else "static ") + f"const {kind} {name}[] = {{\n")
    fmt = {"float": "%.9ef", "double": "%.17g", "unsigned": "%d"}[kind]
    data = np.asarray(rows).ravel()
    for i in range(0, len(data), 8):
        handle.write("    " + ", ".join(fmt % p for p in data[i : i + 8]) + ",\n")
    handle.write("};\n")


def export(net, kit):
    kit.mkdir(exist_ok=True, parents=True)
    for file in FILES:
        shutil.copyfile(ROOT / "deploy" / file, kit / file)
    m = model()
    u = hold(charge(m, mj.MjData(m))[0])
    base = net["robust"].repeat(2, axis=0)
    u[GATES[0] : GATES[0] + len(base), COLS] = base
    assert len(u[::2]) == 1293 and len(GATES) == 4 and len(LAGS) == 8
    assert np.all(np.diff(np.delete(u, COLS, axis=1), axis=0) == 0)
    lengths = [net[f"bank{i}"].shape[1] for i in range(len(GATES))]
    keys = ["mu", "scale", "w0", "b0", "w1", "b1", "w2", "b2"]
    params = np.concatenate(
        [net[f"joint{i}_{k}"].ravel() for i in range(4) for k in keys]
    )
    assert len(params) == 4 * (96 + 48 * 32 + 32 + 32 * 16 + 16 + 16 * 10 + 10)
    library = np.concatenate([net[f"bank{i}"].ravel() for i in range(4)])
    assert len(library) == sum(lengths) * 10 * 6
    with (kit / "weights.inc").open("w") as h:
        emit(h, "unsigned", "wave_gate_ticks", np.array(GATES) // 2, True)
        emit(h, "unsigned", "wave_columns", COLS, True)
        emit(h, "unsigned", "wave_lag_ticks", LAGS // 2, True)
        emit(h, "unsigned", "wave_length", lengths)
        emit(h, "unsigned", "wave_offset", np.cumsum([0] + lengths[:-1]) * 10)
        emit(h, "float", "wave_net", params)
        emit(h, "float", "wave_library", library)
        emit(h, "double", "wave_posture", u[0])
        emit(h, "double", "wave_base", u[::2, COLS])
    return u


def verify(net, u, kit):
    libpath = ROOT / ".cache" / (kit.name + ".so")
    libpath.parent.mkdir(exist_ok=True)
    subprocess.run(
        [
            "cc",
            "-std=c99",
            "-O3",
            "-ffp-contract=off",
            "-Wall",
            "-Werror",
            "-Wextra",
            "-fPIC",
            "-shared",
            str(kit / "wave.c"),
            "-o",
            str(libpath),
        ],
        check=True,
    )
    lib = ct.CDLL(str(libpath))
    for func in [lib.wave_model_bytes, lib.wave_table_bytes]:
        func.restype = ct.c_size_t
    f32 = ct.POINTER(ct.c_float)
    lib.wave_select.argtypes = [ct.c_uint, f32]
    lib.wave_target.argtypes = [
        ct.c_uint,
        ct.POINTER(ct.c_int),
        ct.POINTER(ct.c_double),
    ]
    res = {
        "parameter_count": 4 * (48 * 32 + 32 + 32 * 16 + 16 + 16 * 10 + 10),
        "network_and_normalization_bytes": lib.wave_model_bytes(),
        "command_table_and_index_bytes": lib.wave_table_bytes(),
    }
    # Compare actions across realistic input ranges, outside training examples.
    rng = np.random.default_rng(826243)
    calls = []
    for gate in range(4):
        mu = net[f"joint{gate}_mu"]
        scale = net[f"joint{gate}_scale"]
        samples = (rng.normal(size=(1024, len(mu))) / scale + mu).astype(np.float32)
        for x in samples:
            ptr = x.ctypes.data_as(f32)
            assert lib.wave_select(gate, ptr) == np.argmax(
                predict(net, "joint", gate, x)
            )
            calls.append((gate, ptr))
    assert lib.wave_select(4, calls[0][1]) == -1
    assert (
        lib.wave_select(0, np.full(48, np.nan, dtype=np.float32).ctypes.data_as(f32))
        == -1
    )
    res["matched_decisions"] = len(calls)
    for action in range(10):
        ids = (ct.c_int * 4)(*([action] * 4))
        ctrl = u.copy()
        for gate in range(4):
            apply_action(ctrl, net, gate, action)
        target = np.empty_like(ctrl[::2])
        for t, row in enumerate(target):
            assert (
                lib.wave_target(t, ids, row.ctypes.data_as(ct.POINTER(ct.c_double)))
                == 0
            )
        np.testing.assert_array_equal(target, ctrl[::2])
    res["matched_target_vectors"] = len(target) * 10
    latencies = []
    for gate, ptr in calls:
        start = time.perf_counter_ns()
        lib.wave_select(gate, ptr)
        latencies.append((time.perf_counter_ns() - start) * 1e-3)
    res["select_cpu_us_including_ctypes_p50_p95_p99"] = np.percentile(
        latencies, [50, 95, 99]
    ).tolist()
    res["host"] = "Moying5090"
    res["timed_scope"] = (
        "C wave_select from prepacked float history, includes ctypes call, no sensor transport or actuation"
    )
    return res


def make_example(net, kit, *, weighted=False):
    seed = 71243
    if weighted:
        from weighted import build, trial

        metrics, data = trial(build("joint"), net, "joint", seed=seed)
        note = kit / "README.md"
        note.write_text(
            "# 偏重笔专用权重\n\n14 克笔，内置 4 克配重，位于笔轴正向 49 毫米。初始握位向重端偏移 14 毫米。与均质笔版共用接口，模型参数和动作库各自独立。\n\n"
            + note.read_text()
        )
    else:
        controller = Controller(net, "joint", seed)
        metrics, data = simulate("charge", model(True), controller=controller)
    assert metrics["passed"]
    rng = np.random.default_rng(seed)
    rng.uniform(0.95, 1.05, 4)
    with (kit / "test.txt").open("w") as f:
        for i, choice in zip(GATES, metrics["choices"]):
            x = data["qpos"][i - LAGS][:, COLS] + rng.normal(
                scale=NOISE_Q, size=(len(LAGS), len(COLS))
            )
            rng.normal(scale=NOISE_F, size=(len(LAGS), 4))
            print(
                " ".join(f"{v:.9g}" for v in x.astype(np.float32).ravel()),
                choice,
                file=f,
            )
    exe = ROOT / ".cache" / ("example-" + kit.name)
    subprocess.run(
        [
            "cc",
            "-std=c99",
            "-ffp-contract=off",
            "-O3",
            "wave.c",
            "example.c",
            "-o",
            str(exe),
        ],
        cwd=kit,
        check=True,
    )
    with (kit / "test.txt").open() as inputs:
        subprocess.run([str(exe)], stdin=inputs, check=True)
    return metrics["choices"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weighted", action="store_true")
    args = p.parse_args()
    if args.weighted:
        from weighted import POLICY

        bundles = [(POLICY, "-weighted")]
    else:
        bundles = [(BUNDLE, ""), (MIXED, "-mixed")]
    for bundle, suffix in bundles:
        kit = OUT / ("v3" if args.weighted else "edge") / ("c" + suffix)
        net = load(bundle)
        res = verify(net, export(net, kit), kit)
        res["model_sha256"] = hashlib.sha256(bundle.read_bytes()).hexdigest()
        res["example_decisions"] = make_example(net, kit, weighted=args.weighted)
        with zipfile.ZipFile(
            kit.parent / ("charge" + suffix + "-c99.zip"),
            "w",
            compression=zipfile.ZIP_DEFLATED,
        ) as archive:
            for name in (*FILES, "weights.inc", "test.txt"):
                archive.write(kit / name, name)
        (kit.parent / ("port" + suffix + ".json")).write_text(
            json.dumps(res, indent=2) + chr(10)
        )
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
