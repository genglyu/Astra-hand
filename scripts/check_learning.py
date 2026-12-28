"""Validate published effort, image-only tracking, inference and closed-loop evidence."""

import hashlib
import json
import zipfile
from io import BytesIO

import mujoco as mj
import numpy as np
from camera_edge import CameraPolicy
from check_v3 import replay
from demo import profile
from edge import GATES
from effort import NAMES, WEIGHTS, terms
from effort_eval import OUT, paired
from effort_train import Lab
from fruit import FINGER_DOF, motion_args, periodic_digits, play, specimen
from hand import ROOT
from sight import TICKS, Observer, exposures, sensor_noise
from sight_data import SEEDS
from sight_demo import FOLDER, KEYS, setup
from sight_eval import DEST, OBSERVER, errors, labels
from sight_loop import paired_differences, report
from sight_policy import NET, schedule


def read(path):
    return json.loads(path.read_text())


def effort():
    # Positive work is accounted for before summing across joints.
    dq = np.zeros((1, 22))
    dq[0, :2] = 1.0
    tau = np.zeros_like(dq)
    tau[0, :2] = [1, -1]
    np.testing.assert_allclose(
        terms(dq, tau, np.zeros((2000, 22))), [2.0, 1.0, 0.002, 0.0]
    )
    assert np.isclose(WEIGHTS.sum(), 1.0)
    for k in ("apple", "ball"):
        m = specimen(k)
        cfg = profile(k + "_economy")
        r, d = play(k, m=m, **motion_args(cfg))
        replay(k, m, r, d, OUT)
        assert periodic_digits(d["ctrl"]) == r["periodic_fingers"]
        assert np.allclose(
            r["effort"]["positive_work_j"],
            sum(f["positive_work_j"] for f in r["effort"]["fingers"].values()),
        )
        with np.load(OUT / f"{k}.npz") as src:
            np.testing.assert_allclose(d["torque_nm"], src["torque_nm"], atol=1e-9)
        lab = Lab(k, 1)
        try:
            mat = np.vstack(
                [cfg["grip"], np.add(cfg["grip"], cfg["offset"]), cfg["coefficients"]]
            )
            summary = lab.batch(mat[None], lab.cases(1, 1))[0, 0]
            np.testing.assert_allclose(
                summary[-4:], [r["effort"][c] for c in NAMES], rtol=1e-9
            )
            np.testing.assert_allclose(summary[0], r["turns"], atol=1e-9)
        finally:
            lab.pool.close()
        for stagea, stageb in (("auto", "zero"), ("refine", "task")):
            a, b = [read(OUT / "training" / f"{k}_{s}.json") for s in (stagea, stageb)]
            for key in (
                "seed",
                "rounds",
                "population",
                "validation_seed",
                "n",
                "warm_start",
                "normalization",
            ):
                assert a[key] == b[key]
            assert a["penalty"] > 0 and b["penalty"] == 0
        bench = read(OUT / f"{k}_paired.json")
        results = bench["trials"]
        for policy, rows in results.items():
            prefix = "" if policy == "original" else "_" + policy
            path = ROOT / "controls" / (k + prefix + ".json")
            assert (
                hashlib.sha256(path.read_bytes()).hexdigest()
                == bench["profiles_sha256"][policy]
            )
            assert len(rows) == len(bench["params"]) == bench["n"]
            assert sum(r["passed"] for r in rows) == bench["summary"][policy]["passed"]
            if policy != "economy":
                assert (
                    paired(rows, results["economy"])
                    == bench["paired_vs_economy"][policy]
                )
        for f in FINGER_DOF:
            assert f in r["effort"]["fingers"]
    for file in ("apple_feedback.json", "apple_paired_feedback.json"):
        obj = read(OUT / file)
        src = read(OUT / obj["params_source"])
        assert paired(src["trials"]["economy"], obj["trials"]) == obj["paired"]
        assert all(
            r["camera_seed"] == src["seed"] * 1000 + i
            for i, r in enumerate(obj["trials"])
        )
    print(
        "Paired success, per-joint work, blind torque, optical stop and training parity OK",
        flush=True,
    )


def vision():
    with np.load(DEST / "sample.npz") as src:
        rng = np.random.default_rng([SEEDS["test"] + 200003, 0])
        m = sensor_noise(src["marks"], rng)
        h = src["masks"]
        y = labels(src)
    observer = Observer(OBSERVER)
    test = read(DEST / "test.json")
    with np.load(DEST / "test.npz") as src:
        np.testing.assert_allclose(src["truth"][0], y[TICKS // 10])
        for mode in ("mono25", "mono50", "mono100", "outer50", "rig", "blackout"):
            pred = src[mode]
            metric = errors(src["truth"], pred.astype(np.float64))
            for field in ("mm", "axis_deg"):
                np.testing.assert_allclose(
                    metric[field], test["setups"][mode]["now"][field], atol=5e-5
                )
        for j, t in enumerate(TICKS):
            required = exposures(observer.setup, t)
            # Only the exact past frames have been made available.
            limited = {
                (c, s): (m[s // 10, c], h[s // 10, c])
                for c, ts in required.items()
                for s in ts
            }
            assert max(s for c, s in limited) <= t - 20
            p = observer.predict(t, limited)
            np.testing.assert_allclose(p, src["rig"][0, j], atol=3e-5)
            assert np.isclose(np.linalg.norm(p[3:6]), 1.0)
    with zipfile.ZipFile(DEST / "camera-numpy.zip") as archive:
        assert archive.testzip() is None
        name = "camera-numpy/"
        for script in ("camera_edge.py", "sight.py", "optics.py"):
            assert (
                archive.read(name + script) == (ROOT / "scripts" / script).read_bytes()
            )
        with np.load(BytesIO(archive.read(name + "frames.npz"))) as src:
            inputs = dict(src)
        path = BytesIO(archive.read(name + "mono25.npz"))
        net = CameraPolicy(path)
        for idx, t in enumerate(net.gates):
            assert set(net.required[t][:, 1]) == set(schedule(net.mode, idx)[2])
            for c, s in net.required[t]:
                net.ingest(c, s, inputs[f"rgb_{c}_{s}"])
            result = net.step(t)
            assert not result["missing"]
        np.testing.assert_array_equal(net.targets, inputs["expected_commands"])
        path.seek(0)
        blank = CameraPolicy(path)
        for t in GATES:
            assert blank.step(t)["missing"]
        np.testing.assert_array_equal(blank.targets, blank.net["base"])
    print(
        "Camera geometry, no future frames, 135 observer calls and standalone inference OK",
        flush=True,
    )


def closed_loop():
    for test in ("mount_loop", "closed_loop"):
        data = read(DEST / f"{test}.json")
        assert data["model_sha256"] == hashlib.sha256(NET.read_bytes()).hexdigest()
        assert data["sensors_in_model"] == 0
        assert report(data["trials"], list(data["summary"])) == data["summary"]
        assert paired_differences(data["trials"]) == data["paired"]
    reference = None
    for key, mode in zip(KEYS, ("blind", "rig")):
        meta = read(FOLDER / f"{key}.json")
        row = data["trials"][meta["case"]]
        m = setup(row)
        m.opt.gravity[:] = [0, 0, -9.81]
        assert m.nsensor == 0 and not m.neq
        assert row["scores"][mode]["choices"] == meta["choices"]
        assert meta["min_projection"] > 0.08
        with np.load(FOLDER / f"{key}.npz") as src:
            q = src["qpos"]
            if reference is None:
                reference = q
            else:
                np.testing.assert_array_equal(q[:461], reference[:461])
                for idx, t in enumerate(GATES):
                    valid = src["camera_ms"][idx] >= 0
                    pairs = set(
                        zip(
                            src["camera_view"][idx, valid], src["camera_ms"][idx, valid]
                        )
                    )
                    assert pairs == {
                        (c, s) for c, ts in schedule(mode, idx).items() for s in ts
                    }
                    assert all(s <= t - 20 for c, s in pairs)
            d = mj.MjData(m)
            d.qpos[:] = q[0]
            actual = np.empty_like(q[1:])
            for j, cmd in enumerate(src["ctrl"]):
                d.ctrl[:] = cmd
                mj.mj_step(m, d)
                actual[j] = d.qpos
            np.testing.assert_allclose(actual, q[1:], atol=1e-9, rtol=0)
    print(
        "Closed-loop pairing, sensor visibility, exposure timing and command replay OK",
        flush=True,
    )


def check_learning():
    if (OUT / "apple_paired.json").exists():
        effort()
    if (DEST / "test.json").exists() and OBSERVER.exists():
        vision()
    if (FOLDER / "sight_rig.npz").exists():
        closed_loop()


if __name__ == "__main__":
    check_learning()
