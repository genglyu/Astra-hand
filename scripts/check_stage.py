"""Reproduce the published motor traces, simulate every physics step and check camera-only inference."""

import hashlib
import json
import zipfile

import numpy as np
import poker_play
from mujoco.rollout import Rollout
from snap import OUT as SNAP
from snap_play import CONTROL, play
from spin import DIR, HOLD, PERIOD, ROOT, SETTLE
from spin_camera import Agent
from spin_run import Engine, config
from spin_stop import PATH
from trick_eval import play as trick
from tricks import OUT, TASKS


def load_json(name):
    return json.loads(name.read_text())


def recorded(folder, key):
    disk = folder / f"{key}.npz"
    if not disk.is_file():
        return None
    with np.load(disk, allow_pickle=False) as f:
        return dict(f)


def pen(key, model):
    data = recorded(DIR, key)
    if data is None:
        return
    r = load_json(DIR / f"{key}.json")
    assert r["passed"] and r["goal"] == r["valid_turns"]
    a = Agent(model)
    z = a.net
    n = r["goal"]
    assert len(data["ctrl"]) == SETTLE + n * PERIOD + HOLD
    np.testing.assert_array_equal(
        data["decisions_ms"], SETTLE + np.arange(1, n + 1) * PERIOD
    )
    np.testing.assert_array_equal(
        data["exposure_ms"], data["decisions_ms"][:, None] - [100, 60, 20]
    )
    assert np.all(data["exposure_ms"] % 40 == 0)
    moves = [z["pre"], z["entry"]]
    for k, t in enumerate(data["decisions_ms"]):
        frames = dict(zip(data["exposure_ms"][k], data["frames"][3 * k : 3 * k + 3]))
        cmd, action, good, pred = a.step(t, frames, stop=k == n - 1)
        assert action == data["action"][k]
        np.testing.assert_array_equal(good, data["accepted"][k])
        np.testing.assert_allclose(pred, data["predicted"][k], rtol=0, atol=1.0e-10)
        moves.append(cmd)
    ctrl = np.vstack(moves).repeat(2, axis=0)
    np.testing.assert_allclose(ctrl, data["ctrl"], rtol=0, atol=1.0e-11)
    sim = Engine(z, False)
    d = sim.start(data["row"])
    np.testing.assert_array_equal(d.qpos, data["qpos"][0])
    with Rollout() as lab:
        s, _ = lab.rollout(
            sim.m, d, np.r_[0.0, data["qpos"][0], np.zeros(28)], data["ctrl"]
        )
    np.testing.assert_array_equal(s[0, :, 1:30], data["qpos"][1:])
    np.testing.assert_array_equal(s[0, :, 30:], data["qvel"])
    assert (
        r["hold_span_mm"] < 2
        and r["peak_speed_ratio"] <= 1
        and r["control_violations"] == 0
    )
    assert all(
        1.0 - 0.125 < row[0] < 1.0 + 0.125
        and row[1] > 0.08
        and row[2] > 0.29
        and row[5] > 0.9
        for row in data["stats"]
    )
    print(key, n, "turns, delayed RGB commands and continuous dynamics OK", flush=True)


def pairs(name, model):
    values = recorded(DIR, name)
    if values is None:
        return
    info = load_json(DIR / (name + ".json"))
    assert info["sha256"] == hashlib.sha256(model.read_bytes()).hexdigest()
    for k, obj in info["measurements"].items():
        x = values[k]
        assert len(x) == info["n"] and x[:, 0].max() <= info["horizon"]
        assert obj["completed_and_held"] == x[:, 1].sum()
        assert x[:, 0].mean() == obj["average_turns"]
        assert obj["survival"] == [
            (x[:, 0] >= step + 1).sum() for step in range(info["horizon"])
        ]
    print(name, "paired measurements OK", flush=True)


def tasks():
    for k in (*TASKS, "snap", "poker"):
        folder = SNAP if k == "snap" else poker_play.OUT if k == "poker" else OUT
        data = recorded(folder, k)
        if data is None:
            continue
        if k == "poker":
            r, d = poker_play.verify(poker_play.read(poker_play.CONTROL))
            assert r["strict_coverage"] and r["max_card_sat_overlap_mm"] < 0.24
            np.testing.assert_array_equal(d["full_margin_mm"], data["full_margin_mm"])
            np.testing.assert_array_equal(d["substep_q"], data["substep_q"])
        elif k == "snap":
            with np.load(CONTROL) as f:
                r, d = play(dict(f))
        else:
            r, d = trick(k)
        assert r["passed"] and load_json(folder / f"{k}.json")["passed"]
        for col in ("qpos", "ctrl", "normal_n", "torque_nm", "qvel"):
            np.testing.assert_array_equal(data[col], d[col])
        print(k, "free-body replay OK", flush=True)
    path = poker_play.OUT / "pairs.json"
    if path.is_file():
        info = load_json(path)
        with np.load(path.with_suffix(".npz")) as z:
            for i, k in enumerate(("before", "first", "after")):
                assert int(z["stats"][:, i, 0].sum()) == info[k]["passed"]
            assert np.max(abs(z["offsets_mm"])) <= info["half_width_mm"]


def check():
    tasks()
    for k, model in (("upper", config(0)), ("lower", config(2)), ("feedback", PATH)):
        pen(k, model)
        pairs(
            {
                "upper": "trials_0_16",
                "lower": "trials_2_100",
                "feedback": "feedback_trials",
            }[k],
            model,
        )
    if (DIR / "endurance.npz").is_file():
        from spin_endurance import verify

        verify()
    if (DIR / "occlusion.json").is_file():
        oc = load_json(DIR / "occlusion.json")["rows"]
        for k, row in oc.items():
            assert not (
                row["uv_over_2px"] or row["reversed"] or row["metric_over_5mm_or_3deg"]
            ), k
        for k in ("one_side", "missing", "wrong_color", "reversed"):
            assert oc[k]["uv_count"] == 0
        print("Occlusion evidence OK")
    bundle = DIR / "spin-numpy.zip"
    if bundle.is_file():
        with zipfile.ZipFile(bundle) as z:
            assert z.testzip() is None
            for name in ("spin_camera.py", "spin_roll.py", "spin_example.py"):
                assert z.read(name) == (ROOT / "scripts" / name).read_bytes()
            assert z.read(PATH.name) == PATH.read_bytes()


if __name__ == "__main__":
    check()
