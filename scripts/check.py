"""Re-run the two nominal simulations; validate local evidence if present."""

import hashlib
import json
import subprocess
import zipfile

import numpy as np
from demo import OUT, model, simulate
from hand import WAVE
from pxr import Usd, UsdGeom, UsdPhysics


def verify_recording(task, data, folder=OUT):
    path = folder / f"{task}.npz"
    if path.exists():
        with np.load(path) as recorded:
            for key in ("ctrl", "qpos", "turns", "contacts"):
                np.testing.assert_allclose(
                    recorded[key], data[key], rtol=1e-8, atol=1e-9
                )
    replay = folder / f"{task}_replay.usdc"
    if not replay.exists():
        return
    stage = Usd.Stage.Open(str(replay))
    assert stage.GetTimeCodesPerSecond() == 200
    assert not any(p.HasAPI(UsdPhysics.RigidBodyAPI) for p in stage.Traverse())
    pen = UsdGeom.Xformable(stage.GetPrimAtPath("/World/Replay/Pen"))
    for t in range(int(stage.GetEndTimeCode()) + 1):
        transform = pen.GetLocalTransformation(t)
        np.testing.assert_allclose(
            np.array(transform.ExtractTranslation()),
            data["qpos"][t * 5, 22:25],
            atol=1e-9,
        )
    assert stage.GetPrimAtPath("/World/Replay/Hand/right_index_DP/visuals")
    print(task, "USD replay OK")


def verify_edge():
    from edge import BUNDLE, COLS, MIXED, MODES, features, load
    from experiment import run_episode, setup
    from noise import result as noise_report
    from report import report

    setup(BUNDLE)
    zeros = np.zeros((8, len(COLS)))
    assert features(zeros, None, "joint").shape == (48,)
    for mode in ("tuned", *MODES):
        result, data = run_episode(14.0, 0.70, np.zeros(5), 71243, mode)
        assert len(result["choices"]) == 4 and result["passed"], result
        np.testing.assert_equal(data["ctrl"][::2][:-1], data["ctrl"][1::2])
        np.testing.assert_allclose(data["gravity"], [0.0, 0.0, -9.81])
        print("500 Hz", mode, "OK", round(result["turns"], 4))
    summary = OUT / "edge" / "summary.json"
    if summary.exists():
        current = json.loads(summary.read_text())
        domains = [d for d in current if d != "model_sha256"]
        assert current == report(summary.parent, BUNDLE, domains)
        print("Verified paired outcomes and sampled intervals")
    mixed, recording = run_episode(
        14.0, 0.7, np.zeros(5), 71243, "joint", weights=load(MIXED)
    )
    assert mixed["passed"] and recording["ctrl"].shape == (2585, 22)
    print("500 Hz mixed-noise policy OK", round(mixed["turns"], 4))
    experiment = summary.parent / "noise.json"
    if experiment.exists():
        expected = json.loads(experiment.read_text())
        rows = json.loads((experiment.parent / "noise_trials.json").read_text())
        assert all(len(p) == 5 and len({r["seed"] for r in p}) == 1 for p in rows)
        assert expected == json.loads(json.dumps(noise_report(rows, expected["seed"])))
        print("Noise comparison OK")
    for suffix, path in [("", BUNDLE), ("-mixed", MIXED)]:
        stats = summary.parent / f"port{suffix}.json"
        if stats.exists():
            port = json.loads(stats.read_text())
            assert port["model_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
            assert (
                port["matched_target_vectors"] == 12930
                and port["matched_decisions"] == 4096
            )
            with zipfile.ZipFile(summary.parent / f"charge{suffix}-c99.zip") as kit:
                assert kit.testzip() is None
                for f in (
                    "wave.c",
                    "wave.h",
                    "weights.inc",
                    "example.c",
                    "test.txt",
                    "README.md",
                ):
                    assert (
                        kit.read(f) == (summary.parent / f"c{suffix}" / f).read_bytes()
                    )
            print("Verified C99 package", path.name)
    pair = summary.parent / "example"
    if (pair / "edge_fixed.npz").exists():
        with (
            np.load(pair / "edge_fixed.npz") as a,
            np.load(pair / "edge_joint.npz") as b,
        ):
            np.testing.assert_array_equal(a["qpos"][:461], b["qpos"][:461])
            assert abs(a["turns"][-1] - 1) < 0.06 and abs(b["turns"][-1] - 2) < 0.06
        print("Same-start comparison OK")


def main():
    m = model()
    assert m.nq == 29 and m.nv == 28 and m.nu == 22 and m.neq == 0
    assert m.joint("free_pen").id == 22 and np.isclose(m.body("pen").mass[0], 0.014)
    assert m.ngeom == 119
    print(
        "Sharpa",
        subprocess.check_output(
            ["git", "-C", WAVE, "rev-parse", "HEAD"], text=True
        ).strip(),
    )
    for task in ("charge", "flip"):
        metrics, data = simulate(task, m)
        assert metrics["passed"], metrics
        assert np.allclose(np.square(data["qpos"][:, 25:29]).sum(axis=1), 1.0)
        expected = [0, 0, -9.81] if task == "charge" else [-9.81, 0, 0]
        np.testing.assert_allclose(data["gravity"], expected)
        if task == "flip":
            assert not data["contacts"][220:420].any()
            # Free-joint translational velocity in hand coordinates, before catch.
            dv = np.diff(data["qvel"][219:420, 22:25], axis=0)
            np.testing.assert_allclose(
                dv / data["dt"], np.tile(expected, (200, 1)), atol=1e-9
            )
            print("Free flight 220–420 ms, gravity OK", expected, "m/s²")
        print(task, "OK", metrics["turns"], "turns")
        verify_recording(task, data)
    metric, simple = simulate("flip", m, simple=True)
    assert metric["passed"]
    verify_recording("flip", simple, OUT / "v3" / "simple")
    np.testing.assert_array_equal(simple["qpos"][:296], data["qpos"][:296])
    np.testing.assert_allclose(
        simple["qpos"][:, 22:], data["qpos"][:, 22:], rtol=0, atol=1e-10
    )
    expected = data["ctrl"].copy()
    expected[295:, 9:13] = expected[139, 9:13]
    np.testing.assert_array_equal(expected, simple["ctrl"])
    if (OUT / "v3" / "roles.json").exists():
        from roles import pen_roles

        saved = json.loads((OUT / "v3" / "roles.json").read_text())["pens"]
        for name, test in pen_roles().items():
            for digit, stats in test["fingers"].items():
                check = saved[name]["fingers"][digit]
                assert check["ms_gt_10mN"] == stats["ms_gt_10mN"]
                for mode in ("hold", "no_launch", "no_catch"):
                    if mode in stats:
                        assert stats[mode]["passed"] == check[mode]["passed"]
                        np.testing.assert_allclose(
                            stats[mode]["turns"], check[mode]["turns"], atol=1e-8
                        )
        rows = saved["flip"]["offset_checks"]
        assert len(rows) == 81 and all(
            r["original"] == r["no_middle_catch"] for r in rows
        )
        assert (
            sum(r["original"] for r in rows) == 37
            and sum(r["no_index_middle_catch"] for r in rows) == 24
        )
        print("Pen roles and reduced catch verified")
    probe = OUT / "isaac/probe.json"
    if probe.exists():
        report = json.loads(probe.read_text())
        assert report["passed"] and set(report["joint_names"]) == set(data["joints"])
        stage = Usd.Stage.Open(str(OUT / "isaac/scene.usda"))
        assert stage.GetPrimAtPath("/World/Hand/right_index_DP/visuals")
        assert sum(p.IsA(UsdPhysics.Scene) for p in stage.Traverse()) == 1
        print("PhysX joint map, stage and recorded lift OK")
    if (OUT / "sweep.json").exists():
        sweep = json.loads((OUT / "sweep.json").read_text())
        assert len(sweep) == 36
        for task in ("charge", "flip"):
            adaptive = [r for r in sweep if r["task"] == task and r["adaptive"]]
            assert len(adaptive) == 9 and all(r["passed"] for r in adaptive)
            print(task, "recorded adaptive sweep OK")
    sensors = OUT / "sensors.json"
    if sensors.exists():
        raw = json.loads(sensors.read_text())
        assert raw["charge"]["tip_elastomer_contact_ms"] == 0
        assert raw["flip"]["longest_no_pen_hand_contact"]["duration_ms"] == 291
        for task in ("charge", "flip"):
            rows = np.loadtxt(OUT / f"{task}_sensors.csv", delimiter=",", skiprows=1)
            camera = raw[task]["camera"]
            np.testing.assert_allclose(rows[:, 1].max(), camera["peak_endpoint_m_s"])
        print("Sensor profiles and endpoint speeds OK")
    verify_edge()
    from check_v3 import verify

    verify()
    from check_learning import check_learning

    check_learning()
    from check_stage import check as check_stage

    check_stage()
    from t800_model import OUT as robot_output
    from t800_model import ROBOT

    if (robot_output / "poker.json").is_file():
        if ROBOT.is_file():
            import chop_check
            import t800_audit
            import t800_record

            chop_check.check()
            for name in t800_record.SCALES:
                t800_record.check(name)
            if (robot_output / "paired" / "pen.json").is_file():
                import paired_tasks

                for name in paired_tasks.TASKS:
                    paired_tasks.record(name, check=True)
            for eye in ("stereo", "mono"):
                t800_audit.check(robot_output / f"loop_{eye}100")
            if (robot_output.parent / "magic" / "wristdrop.json").is_file():
                import magic_check

                magic_check.check()
        else:
            print(
                "T800 Pro recordings present. Install the optional vendor model with ./run.sh setup-t800 to verify them."
            )
    for movie in (
        OUT / "wave01.mp4",
        OUT / "wave01_realtime.mp4",
        OUT / "edge" / "control.mp4",
    ):
        if not movie.exists():
            continue
        subprocess.run(
            ["ffmpeg", "-loglevel", "error", "-xerror", "-i", movie, "-f", "null", "-"],
            check=True,
        )
        print(movie.name, "decode OK")


if __name__ == "__main__":
    main()
