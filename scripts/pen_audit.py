"""Independent command, contact and dynamics replays for extended pen trials."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from hand import ROOT
from palm_runtime import replay as receive
from pen_balance import early
from pen_inertia import proof
from pen_judge import digest
from pen_lab import BASE, FRAC, configure, plant
from pen_policy import read_camera
from pen_protocol import checksum, dump
from pen_runtime import replay as spin
from pen_short import BAL, EDGE
from pen_verify import full_replay
from toss_lab import return_errors, score
from toss_policy import LEN, PRE
from toss_series import aggregate


def read(path):
    return json.loads(path.read_text())


def load(path):
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def integrity():
    from pen_bounds import proof as bounds_proof

    m = plant()
    tests = []
    for z in (
        [14.0, -14.0, 0.7, FRAC],
        [14.0, 14.0, 0.7, FRAC],
        [11.52, -5.81, 0.855, 0.302],
        [21.0, 17.8, 0.356, 0.388],
        [9.6, -1.0, 1.035, 0.413],
    ):
        a = plant(*z)
        configure(m, *z)
        for field in ("mass", "ipos", "iquat", "inertia"):
            np.testing.assert_allclose(
                getattr(m.body("pen"), field),
                getattr(a.body("pen"), field),
                atol=1e-12,
                rtol=1.0e-11,
            )
        for field in ("mass", "inertia"):
            assert np.all(getattr(m.body("pen"), field) > 0)
        assert (
            m.neq == 0 and m.nv == 28 and np.array_equal(m.opt.gravity, [0, 0, -9.81])
        )
        tests.append(z)
    return {
        "against_recompiled": tests,
        "independent_tensor": proof(),
        "two_end_contacts": bounds_proof(),
    }


def verify_early():
    net, probe = load(EDGE), load(BAL)
    folder = BASE / "early"
    total = pictures = 0
    m = plant(full=True, audit=False)
    d = mj.MjData(m)
    assert m.nsensordata == 0
    for f in sorted(folder.glob("sample_*.npz")):
        capture = load(f)
        p = np.stack([read_camera(im) for im in capture["early_rgb"]])
        assert np.array_equal(p, capture["early_pixels"], equal_nan=True)
        raw = capture["prior"]
        mem = None if np.isnan(raw) else float(raw)
        if f.stem.endswith("_0"):
            assert early(probe, p, capture["early_encoders"]) == mem
        cmd, _, _ = spin(net, capture["rgb"], capture["encoders"], mem)
        assert np.array_equal(cmd, capture["commands"])
        assert full_replay(m, d, capture) == 0.0
        total += 1
        pictures += len(p) + len(capture["rgb"]) - 1
    assert total == 24
    return {"full_replays": total, "raw_frames": pictures, "max_qpos_error": 0.0}


def verify_palm_sample(m, d, net, f, mode, row):
    trace = load(f)
    cmd, _ = receive(net, trace["rgb"], trace["encoders"], mode)
    assert np.array_equal(cmd, trace["commands"])
    assert digest(cmd) == row["action_hash"]
    z = trace["z"]
    configure(m, *z, d=d)
    mj.mj_resetData(m, d)
    d.qpos[:] = trace["qpos"][0]
    obj = m.geom("barrel").id
    n = 2 * len(cmd)
    q = np.empty((n + 1, 29))
    q[0] = d.qpos
    no_contact = np.empty(n, bool)
    k = 0
    for u in cmd:
        d.ctrl[:] = u
        for _ in range(2):
            mj.mj_step(m, d)
            no_contact[k] = not np.any(d.contact.geom == obj)
            k += 1
            q[k] = d.qpos
    assert not (
        np.any(d.qfrc_applied)
        or np.any(d.xfrc_applied)
        or any(w.number for w in d.warning)
    )
    assert np.array_equal(q, trace["qpos"]) and np.array_equal(
        no_contact, trace["free"]
    )
    assert abs(d.time - n * 0.001) < 1.0e-8
    for i, r in enumerate(row["throws"]):
        t = PRE + i * LEN
        s = np.column_stack(
            [
                np.arange(t + 1, t + LEN + 1) * 0.001,
                q[t + 1 : t + LEN + 1],
                trace["qvel"][t : t + LEN],
            ]
        )
        _, v = score(
            s[None],
            trace["sensors"][None, t : t + LEN],
            z[None],
            free=no_contact[None, t : t + LEN],
        )
        dist, angle = return_errors(q[PRE], q[t + LEN])
        assert (
            r["flight_ms"] == v[0, 5]
            and r["distance_mm"] == dist
            and r["angle_deg"] == angle
        )
        assert not r["retrieved"] or (v[0, 1] and row["ready"] and r["valid_command"])
        assert r["home"] == bool(r["retrieved"] and dist < 12.0 and angle < 12.0)
    return len(trace["rgb"]) * 3


def verify_palm(folder, model=None):
    import toss_series

    dst = BASE / folder
    doc = read(dst / "manifest.json")
    stats = read(dst / "metrics.json")
    m = plant(full=True, audit=False)
    m.opt.gravity[:] = [-9.81, 0, 0]
    d = mj.MjData(m)
    assert m.nsensordata == 0 and m.neq == 0
    raw = sample = episodes = count = 0
    prev = toss_series.NUMBER
    toss_series.NUMBER = doc["cycles"]
    try:
        for mode, report in stats.items():
            if model is None:
                path = ROOT / (
                    "models/pen_toss_"
                    + ("home" if mode == "local" else "anchor")
                    + ".npz"
                )
                expected = doc["policy"][mode]
            else:
                path = model
                expected = doc["model_sha256"]
            assert checksum(path) == expected
            net = load(path)
            root = dst / mode
            data = load(root / "records.npz")
            rows = read(root / "result.json")["records"]
            assert (
                len(rows) == len(data["pixels"]) == report["all"]["count"]
                and aggregate(rows) == report
            )
            for i, r in enumerate(rows):
                u, _ = receive(
                    net, data["pixels"][i], data["encoders"][i], mode, extracted=True
                )
                assert digest(u) == r["action_hash"]
                episodes += 1
                count += len(r["throws"])
                name = root / f"{r['group']}_{r['pair']}_{r['sign']:+d}.npz"
                if name.exists():
                    raw += verify_palm_sample(m, d, net, name, mode, r)
                    sample += 1
    finally:
        toss_series.NUMBER = prev
    assert sample > 0
    return {
        "sensor_sessions": episodes,
        "throws": count,
        "raw_rgb_frames": raw,
        "full_physics_sessions": sample,
        "max_qpos_error": 0,
        "contact_mismatches": 0,
    }


def verify_shift(folder, model):
    root = BASE / folder
    plan = read(root / "plan.json")
    assert checksum(model) == plan["model"]
    net = load(model)
    cases = 0
    for mode, v in read(root / "metrics.json").items():
        t = load(root / (mode + ".npz"))
        rows = read(root / (mode + ".json"))["records"]
        assert aggregate(rows) == v
        for i, r in enumerate(rows):
            u, _ = receive(net, t["pixels"][i], t["encoders"][i], mode, extracted=True)
            assert digest(u) == r["action_hash"]
            cases += 1
    return {"sensor_sessions": cases, "throws": cases * plan["cycles"]}


def verify_mass(folder):
    root = BASE / folder
    plan = read(root / "protocol.json")
    net = load(EDGE)
    probe = load(BAL)
    name = next(k for k in plan["models"] if k.startswith("pen_toss_"))
    path = ROOT / "models" / (name + ".npz")
    assert checksum(path) == plan["models"][name]
    toss = load(path)
    ns = nt = 0
    for build in plan["builds"]:
        data = load(root / build / "records.npz")
        rows = read(root / build / "rows.json")
        next_memory = None
        for i, r in enumerate(rows["spin"]):
            mem = (
                early(probe, data["early_pixels"][i], data["early_encoders"][i])
                if not r["index"]
                else next_memory
            )
            assert r["memory_in"] == mem
            u, next_memory, _ = spin(
                net, data["pixels"][i], data["encoders"][i], mem, extracted=True
            )
            assert next_memory == r["memory_out"] and digest(u) == r["actions_sha256"]
            ns += 1
        for i, r in enumerate(rows["toss"]):
            u, _ = receive(
                toss, data["toss_pixels"][i], data["toss_encoders"][i], extracted=True
            )
            assert digest(u) == r["action_hash"]
            nt += 1
    return {"spin_attempts": ns, "throw_sessions": nt}


def run(opt):
    models = ROOT / "models"
    tests = {
        "physical_inertia": integrity,
        "early": verify_early,
        "series": lambda: verify_palm("series", models / "pen_toss_home.npz"),
        "anchor": lambda: verify_palm("anchor", models / "pen_toss_anchor.npz"),
        "probe_series": lambda: verify_palm(
            "probe_series", models / "pen_toss_probe.npz"
        ),
        "long": lambda: verify_palm("long"),
        "toss_shift": lambda: verify_shift(
            "toss_shift", models / "pen_toss_anchor.npz"
        ),
        "robust_shift": lambda: verify_shift(
            "robust_shift", models / "pen_toss_robust.npz"
        ),
        "inertia": lambda: verify_mass("inertia"),
    }
    out = {}
    for key, fn in tests.items():
        out[key] = fn()
        print(key, out[key] if key != "physical_inertia" else "OK", flush=True)
    dump(opt.out, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=BASE / "verified.json")
    run(p.parse_args())
