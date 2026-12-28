"""Validate dynamics, measurement timing and saved evidence for in-hand trials."""

import hashlib
import json
import subprocess
import zipfile

import mujoco as mj
import numpy as np
from demo import profile
from edge import GATES, load
from fruit import FINGER_DOF, PERIOD, motion_args, play, specimen
from hand import ROOT
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation
from weighted import OUTPUT, POLICIES, POLICY, VISUAL, build, fixed, trial


def read(name):
    return json.loads((OUTPUT / f"{name}.json").read_text())


def replay(name, m, r, data, folder=OUTPUT):
    q = data["qpos"]
    u = data["ctrl"]
    assert r["passed"] and r["sensors_in_model"] == 0 and not m.neq and not m.nmocap
    assert m.jnt_type[22] == mj.mjtJoint.mjJNT_FREE
    np.testing.assert_allclose(np.linalg.norm(m.opt.gravity), 9.81)
    np.testing.assert_array_equal(u[::2][: len(u) // 2], u[1::2])
    assert data["penetration_m"][0] == 0 and data["dt"] == 0.001
    np.testing.assert_allclose(np.linalg.norm(q[:, 25:29], axis=1), 1, atol=1e-11)
    # Independent roll-forward from just the initial pose and the motor commands.
    d = mj.MjData(m)
    d.qpos[:] = q[0]
    recorded = np.empty_like(q[1:])
    for i, cmd in enumerate(u):
        d.ctrl[:] = cmd
        mj.mj_step(m, d)
        recorded[i] = d.qpos
    np.testing.assert_allclose(recorded, q[1:], atol=1e-10, rtol=0.0)
    if (folder / f"{name}.npz").exists():
        with np.load(folder / f"{name}.npz") as disk:
            for key in ("qpos", "ctrl", "gravity", "turns", "contacts", "normal_n"):
                np.testing.assert_allclose(data[key], disk[key], rtol=1e-8, atol=1e-9)
        np.testing.assert_allclose(
            r["turns"],
            json.loads((folder / f"{name}.json").read_text())["turns"],
            atol=1e-9,
        )
        csv = np.loadtxt(folder / f"{name}.csv", delimiter=",", skiprows=1)
        np.testing.assert_allclose(csv[:, 8], data["turns"][1:], atol=1e-8)
    path = folder / f"{name}_replay.usdc"
    if path.exists():
        stage = Usd.Stage.Open(str(path))
        assert (
            stage.GetTimeCodesPerSecond() == 200
            and stage.GetEndTimeCode() == len(q[::5]) - 1
        )
        assert not any(p.HasAPI(UsdPhysics.RigidBodyAPI) for p in stage.Traverse())
        assert stage.GetPrimAtPath("/World/Replay/Hand/right_index_DP/visuals")
        item = "Pen" if name == "weighted" else "Item"
        prim = UsdGeom.Xformable(stage.GetPrimAtPath("/World/Replay/" + item))
        transforms = np.stack(
            [np.array(prim.GetLocalTransformation(i)).T for i in range(len(q[::5]))]
        )
        np.testing.assert_allclose(transforms[:, :3, 3], q[::5, 22:25], atol=1e-10)
        np.testing.assert_allclose(
            transforms[:, :3, :3],
            Rotation.from_quat(q[::5, 25:29], scalar_first=True).as_matrix(),
            atol=1e-9,
        )
    print(folder.name, name, "motor-only dynamics and replay OK", round(r["turns"], 6))


def policies():
    m = build()
    pen = m.body("pen")
    np.testing.assert_allclose(pen.ipos, [0, 0, 0.014], atol=1e-12)
    np.testing.assert_allclose(pen.mass, 0.014)
    assert not m.geom("insert").contype[0] and not m.geom("insert").conaffinity[0]
    ref, data = trial(m, fixed())
    replay("weighted", m, ref, data)
    # The two bodies have equal mass and geometry. Only the initial grip differs.
    for sign in (1, -1):
        test = build(slug_mm=sign * 49)
        for aligned in (True, False):
            r, d = trial(test, fixed(), center=aligned)
            assert r["passed"] == aligned
            np.testing.assert_array_equal(d["ctrl"], data["ctrl"])
            if aligned:
                np.testing.assert_allclose(d["com_m"][0], data["com_m"][0], atol=1e-12)
    if not POLICY.exists():
        return
    net = load(POLICY)
    for mode in POLICIES[1:]:
        r, d = trial(build(mode), net, mode, seed=71243)
        assert r["passed"] and r["sensors_in_model"] == (4 if mode == "binary" else 0)
        np.testing.assert_array_equal(d["qpos"][:461], data["qpos"][:461])
        if mode in VISUAL:
            age = np.asarray(GATES)[:, None] - d["camera_ms"]
            assert age.min() >= 10 and age.max() <= 80
            assert np.all(d["camera_ms"] % VISUAL[mode] == 0)
            assert d["camera_px"].shape == (4, 80 // VISUAL[mode], 2, 3)
        if mode == "binary":
            assert np.isin(d["switch_bits"], [0, 1]).all()
        else:
            assert d["normal_n"].size == 0
    print("End weights, no-pad variants and causal samples OK")


def outcomes():
    if (OUTPUT / "weighted_bench.json").exists():
        report = read("weighted_bench")
        assert report["model_sha256"] == hashlib.sha256(POLICY.read_bytes()).hexdigest()
        rows = report["trials"]
        assert len(rows) == report["n"]
        for pair in rows:
            assert [x["policy"] for x in pair] == list(POLICIES)
            for key in ("delta", "mass_g", "friction", "seed"):
                assert all(x[key] == pair[0][key] for x in pair)
        passed = np.array([[r["passed"] for r in row] for row in rows])
        for col, mode in enumerate(POLICIES):
            result = report["summary"][mode]
            assert result["passed"] == passed[:, col].sum()
            assert result["rescued_vs_blind"] == (passed[:, col] & ~passed[:, 0]).sum()
            assert result["lost_vs_blind"] == (passed[:, 0] & ~passed[:, col]).sum()
    for folder in (
        OUTPUT,
        OUTPUT / "holdout",
        OUTPUT / "simple",
        OUTPUT / "simple" / "holdout",
        OUTPUT / "five",
    ):
        for path in list(folder.glob("apple*_orientation.json")) + list(
            folder.glob("*_bench.json")
        ):
            if path.name.startswith(("weighted", "rgb")):
                continue
            report = json.loads(path.read_text())
            rows = report["trials"]
            assert len(rows) == report["n"]
            assert report["summary"]["two_turns"] == sum(r["passed"] for r in rows)
            assert report["summary"]["retained"] == sum(r["retained"] for r in rows)
            if (
                folder in (OUTPUT / "simple", OUTPUT / "five")
                and (OUTPUT / path.name).exists()
            ):
                original = json.loads((OUTPUT / path.name).read_text())
                if original["seed"] == report["seed"] and original["n"] == report["n"]:
                    for first, second in zip(original["trials"], rows, strict=True):
                        assert all(
                            first.get(k) == second.get(k)
                            for k in (
                                "yaw_deg",
                                "mass_g",
                                "delta_mm",
                                "friction",
                                "camera_seed",
                            )
                        )
            if "orientation" in path.name:
                assert all(r["initial_depth_mm"] == 0 for r in rows)
            if "_camera_" in path.name:
                other = json.loads(
                    path.with_name(path.name.replace("_camera_", "_")).read_text()
                )
                for a, b in zip(other["trials"], rows, strict=True):
                    assert all(
                        a.get(k) == b.get(k)
                        for k in ("yaw_deg", "mass_g", "delta_mm", "friction")
                    )
    if (OUTPUT / "rgb_bench.json").exists():
        bench = read("rgb_bench")
        for name, rows in bench["trials"].items():
            assert len(rows) == bench["n"]
            assert bench["summary"][name]["passed"] == sum(r["passed"] for r in rows)
            err = np.concatenate([row["error_px"] for row in rows])
            np.testing.assert_allclose(
                np.percentile(err, 95), bench["summary"][name]["p95_px"]
            )
    if (OUTPUT / "charge-weighted-c99.zip").exists():
        result = read("port-weighted")
        assert result["model_sha256"] == hashlib.sha256(POLICY.read_bytes()).hexdigest()
        assert (
            result["matched_decisions"] == 4096
            and result["matched_target_vectors"] == 12930
        )
        with zipfile.ZipFile(OUTPUT / "charge-weighted-c99.zip") as kit:
            assert kit.testzip() is None
            for name in kit.namelist():
                assert (OUTPUT / "c-weighted" / name).read_bytes() == kit.read(name)
    if (OUTPUT / "comparison/setup.json").exists():
        with (
            np.load(OUTPUT / "comparison/apple_timed.npz") as a,
            np.load(OUTPUT / "comparison/apple_camera.npz") as b,
        ):
            np.testing.assert_array_equal(a["qpos"][:4801], b["qpos"][:4801])
            assert a["turns"][-1] < 1.75 and abs(b["turns"][-1] - 2) < 0.06
    print("Paired outcomes and optional artifacts OK")


def verify_links(path, m, data):
    with np.load(path) as f:
        assert f["names"].tolist() == [m.body(i).name for i in range(m.nbody)]
        assert list(data["fingers"]) == f["digits"].tolist()
        by_link = f["force_by_link_n"]
        contact = f["strongest_xyz_n"]
        for j, digit in enumerate(data["fingers"]):
            group = [
                i
                for i, s in enumerate(f["names"])
                if s.startswith("right_" + digit + "_")
            ]
            load = by_link[:, group].sum(1)
            np.testing.assert_allclose(load, data["normal_n"][:, j], atol=1e-10)
            assert np.all(contact[:, j, 3] <= load + 1e-10)
            active = load > 0.01
            assert np.all(contact[active, j, 3] > 0)
            dist = np.linalg.norm(
                contact[active, j, :3] - data["qpos"][:-1][active, 22:25], axis=1
            )
            assert np.all((dist > 0.023) & (dist < 0.043))


def check_roles(kind, original):
    from roles import phase_data

    m = specimen(kind)
    spec = profile(kind + "_simple")
    r, data = play(kind, m=m, simple=spec)
    assert abs(r["turns"] - r["integrated_spin_turns"]) < 0.025
    replay(kind, m, r, data, OUTPUT / "simple")
    np.testing.assert_array_equal(original["qpos"][0], data["qpos"][0])
    start, stop = data["settle_steps"], data["stop_steps"]
    static = ("index", "thumb" if kind == "apple" else "ring")
    for name, sl in FINGER_DOF.items():
        held = np.ptp(data["ctrl"][start + 250 : stop - 170, sl], axis=0).max() == 0
        assert held == (name in static)
    if not (OUTPUT / "roles.json").exists():
        return
    records = read("roles")[kind]
    travel = []
    for key, run, folder in (
        ("original", original, OUTPUT),
        ("simple", data, OUTPUT / "simple"),
    ):
        verify_links(folder / f"{kind}_links.npz", m, run)
        stats, torque = phase_data(m, run)
        baseline = records[key]["baseline"]
        for phase in ("grasp", "turn", "hold"):
            for digit in FINGER_DOF:
                a, b = [x[phase]["contacts"][digit] for x in (stats, baseline)]
                assert a["ms_gt_10mN"] == b["ms_gt_10mN"]
                np.testing.assert_allclose(a["net_mNms"], b["net_mNms"], atol=1e-8)
        csv = np.loadtxt(folder / f"{kind}_torque.csv", skiprows=1, delimiter=",")
        np.testing.assert_allclose(csv[:, 1:], torque, atol=1e-10)
        travel.append(sum(stats["turn"]["joint_travel_deg"][x] for x in static))
        assert all(
            stats[x]["contacts"]["index"]["ms_gt_10mN"] == 0
            for x in ("grasp", "turn", "hold")
        )
    assert travel[1] < 0.05 * travel[0]
    assert records["simple"]["hold_index"]["result"]["passed"]
    for digit in r["periodic_fingers"]:
        assert not records["simple"]["hold_" + digit]["result"]["passed"]
    for group, early in ((("thumb",), True), (("thumb", "index"), False)):
        result, run = play(kind, m=m, freeze=group, before_grip=early)
        sample = records["original"][("open_" if early else "hold_") + "_".join(group)][
            "result"
        ]
        np.testing.assert_allclose(result["turns"], sample["turns"], atol=1e-9)
        assert not result["passed"] and not sample["passed"]
        first = 0 if early else start
        for finger in group:
            assert not np.any(np.ptp(run["ctrl"][first:, FINGER_DOF[finger]], axis=0))
    print(
        kind,
        "verified contact moments, freeze tests and reduced travel",
        np.round(travel, 1),
    )


def check_five(original):
    from roles import phase_data

    m = specimen("apple")
    cfg = motion_args(profile("apple_five"))
    ref, data = play("apple", m=m, **cfg)
    replay("apple", m, ref, data, OUTPUT / "five")
    assert abs(ref["turns"] - ref["integrated_spin_turns"]) < 0.025
    np.testing.assert_array_equal(original["qpos"][0], data["qpos"][0])
    first = data["settle_steps"]
    stop = data["stop_steps"]
    assert stop - first == 10 * PERIOD
    active = data["normal_n"][first:stop, 1:].reshape(10, PERIOD, 5)
    counts = (active > 0.1).sum(1)
    assert counts.min() > 10
    if not (OUTPUT / "roles.json").exists():
        return
    report = read("roles")["apple"]["five"]
    verify_links(OUTPUT / "five" / "apple_links.npz", m, data)
    measured, torque = phase_data(m, data)
    saved = np.loadtxt(OUTPUT / "five" / "apple_torque.csv", skiprows=1, delimiter=",")
    np.testing.assert_allclose(saved[:, 1:], torque, atol=1e-10)
    for j, (digit, sl) in enumerate(FINGER_DOF.items()):
        phase = report["baseline"]["turn"]
        np.testing.assert_array_equal(phase["cycles_gt_100mN_ms"][digit], counts[:, j])
        assert phase["contacts"][digit]["ms_gt_10mN"] == int(
            (active[:, :, j] > 0.01).sum()
        )
        np.testing.assert_allclose(
            measured["turn"]["contacts"][digit]["net_mNms"],
            phase["contacts"][digit]["net_mNms"],
            atol=1e-9,
        )
        result, trial = play("apple", m=m, **cfg, freeze=(digit,))
        np.testing.assert_array_equal(
            trial["qpos"][: first + 1], data["qpos"][: first + 1]
        )
        expected = data["ctrl"].copy()
        expected[first:, sl] = expected[first - 1, sl]
        np.testing.assert_array_equal(expected, trial["ctrl"])
        assert not result["passed"]
        np.testing.assert_allclose(
            result["turns"], report["hold_" + digit]["result"]["turns"], atol=1e-8
        )
    print("Five fingers loaded on all ten strokes, five paired hold tests OK")


def verify():
    policies()
    for kind in ("ball", "apple"):
        m = specimen(kind)
        r, data = play(kind, m=m)
        assert abs(r["turns"] - r["integrated_spin_turns"]) < 0.025
        replay(kind, m, r, data)
        check_roles(kind, data)
    check_five(data)
    r, d = play("apple", camera_seed=777)
    assert r["passed"] and r["policy"] == "top_camera"
    np.testing.assert_array_equal(np.diff(d["camera_ms"]), 20)
    np.testing.assert_array_equal(d["qpos"][:4381], data["qpos"][:4381])
    assert d["camera_ms"][-1] == d["stop_steps"] - 20
    assert d["camera_px"].shape[1:] == (2, 3)
    outcomes()
    for file in sorted(OUTPUT.rglob("*.mp4")):
        if file.name.endswith(".part.mp4"):
            continue
        subprocess.run(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-xerror",
                "-i",
                str(file),
                "-f",
                "null",
                "-",
            ],
            check=True,
        )
        print(file.relative_to(ROOT), "decode OK")


if __name__ == "__main__":
    verify()
