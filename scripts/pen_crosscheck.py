"""Independent full-mesh physical replays and sensor-only verification of follow-ups."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import mujoco as mj
import numpy as np
from hand import ROOT
from pen_audit import load, read
from pen_balance import SPAN
from pen_dual import command, prior
from pen_extend import replay as continued
from pen_judge import digest
from pen_lab import BASE, U0, configure, plant
from pen_live import replay as drive
from pen_policy import read_camera
from pen_protocol import checksum, dump
from pen_short import BAL, EDGE
from pen_streak import perf
from toss_hold import replay as land
from toss_series import aggregate
from toss_shift import fault

MODELS = ROOT / "models"


class Verify:
    """The secondary model has the original Wave meshes, no evaluation sensors."""

    def __init__(self):
        self.ref = plant(full=True, audit=False)
        self.m = plant(full=True, audit=False)
        self.d = mj.MjData(self.m)
        assert not self.m.nsensor and not self.m.neq
        self.raw = 0
        self.runs = 0
        self.samples = 0
        self.ticks = 0

    def physics(self, data, condition=None, seed=None):
        m, d = self.m, self.d
        if condition is not None:
            fault(m, self.ref, SimpleNamespace(), seed + 75, condition)
        configure(m, *data["z"], d=d)
        mj.mj_resetData(m, d)
        actual = np.empty_like(data["qpos"])
        if "start" in data:
            d.qpos[:] = data["start"][1:30]
            d.qvel[:] = data["start"][30:58]
        else:
            d.qpos[:] = data["qpos"][0]
        if "approach" in data:
            d.ctrl[:] = U0
            for row in data["approach"]:
                mj.mj_step(m, d)
                assert np.array_equal(d.qpos, row[1:30])
                self.ticks += 1
        actual[0] = d.qpos
        free = np.empty(len(actual) - 1, dtype=bool)
        pen = m.geom("barrel").id
        j = 0
        for u in data["commands"]:
            d.ctrl[:] = u
            for _ in range(2):
                mj.mj_step(m, d)
                if "free" in data:
                    free[j] = not np.any(d.contact.geom == pen)
                j += 1
                actual[j] = d.qpos
        assert j + 1 == len(actual)
        assert not any(w.number for w in d.warning)
        assert not np.any(d.xfrc_applied) and not np.any(d.qfrc_applied)
        assert np.array_equal(actual, data["qpos"]), np.max(abs(actual - data["qpos"]))
        if "free" in data:
            assert np.array_equal(free, data["free"])
        self.runs += 1
        self.raw += int(np.prod(data["rgb"].shape[:-3])) + len(
            data.get("early_rgb", [])
        )
        self.ticks += j

    def stats(self):
        return {
            "replayed_commands": self.samples,
            "full_physics_runs": self.runs,
            "raw_frames_including_reuse": self.raw,
            "physics_steps": self.ticks,
            "max_qpos_difference": 0.0,
        }


def pixels(d):
    for k in ("", "early_"):
        if k + "rgb" in d:
            p = np.stack([read_camera(f) for f in d[k + "rgb"]])
            assert np.array_equal(p, d[k + "pixels"], equal_nan=True)


def fingers(name):
    root = BASE / name
    plan = read(root / "protocol.json")
    net = MODELS / ("pen_pairs.npz" if name == "pairs" else "pen_mixed.npz")
    assert checksum(net) == plan["model"]
    ctrl = load(net)
    check = Verify()
    for mode in plan["conditions"]:
        folder = root / mode
        raw = load(folder / "records.npz")
        records = folder / ("result.jsonl" if name == "pairs" else "results.jsonl")
        rows = [json.loads(l) for l in records.read_text().splitlines()]
        assert len(raw["pixels"]) == len(rows) == len(plan["cases"]) * 6
        mem = None
        for j, r in enumerate(rows):
            if r["index"] == 0 or mode in ("reset", "forget"):
                mem = None
            if name == "mix":
                mem = prior(ctrl, raw["early_pixels"][j], raw["early_encoders"][j], mem)
            assert mem == r["memory_in"]
            u, mem = drive(
                ctrl, None, "nominal", raw["pixels"][j], raw["encoders"][j], mem
            )
            if name == "mix":
                x = command(ctrl, raw["early_encoders"][j, 0])
                u = np.vstack([np.tile(x, (SPAN // 2, 1)), u])
            assert digest(u) == r["actions_sha256"] and mem == r["memory_out"]
            check.samples += 1
            if (
                r["pair"] == 0
                and r["group"] == "opposite"
                and mode not in ("reset", "forget")
            ):
                d = load(folder / f"opposite_{r['sign']:+d}_{r['index']}.npz")
                pixels(d)
                for k in raw:
                    assert np.array_equal(raw[k][j], d[k], equal_nan=True)
                assert np.array_equal(d["commands"], u)
                check.physics(d)
    return check.stats()


def longrun(name):
    folder = BASE / name
    plan = read(folder / "protocol.json")
    model = MODELS / "pen_steady.npz"
    n = plan["turns"]
    net = load(EDGE)
    probe = load(BAL)
    assert checksum(EDGE) == plan["model"] and checksum(BAL) == plan["probe"]
    steady = None
    if plan["steady"]:
        assert checksum(model) == plan["steady"]
        steady = load(model)
    check = Verify()
    allrows = []
    metrics = read(folder / "metrics.json")
    for g in metrics:
        data = load(folder / f"{g}.npz")
        rows = [json.loads(l) for l in (folder / f"{g}.jsonl").read_text().splitlines()]
        reference = [
            json.loads(l)
            for l in (BASE / "streak" / f"{g}.jsonl").read_text().splitlines()
        ]
        for j, (r, first) in enumerate(zip(rows, reference, strict=True)):
            u, mem, end = continued(
                net,
                probe,
                n,
                *(
                    data[k][j]
                    for k in ["early_pixels", "early_encoders", "pixels", "encoders"]
                ),
                steady,
            )
            assert (
                digest(u) == r["command_hash"]
                and mem == r["early"]
                and end == r["memory_out"]
            )
            for k in ("group", "pair", "sign", "early", "initial_frame", "z"):
                assert r[k] == first[k]
            assert r["cycles"][:5] == first["cycles"][:5]
            check.samples += 1
            if not r["pair"]:
                f = f"{g}_{r['sign']:+d}.npz"
                d = load(folder / f)
                pixels(d)
                assert np.array_equal(u, d["commands"])
                for k in data:
                    assert np.array_equal(data[k][j], d[k], equal_nan=True)
                check.physics(d)
                with np.load(BASE / "streak" / f) as ref:
                    for k, b in [("commands", 1320), ("qpos", 2641)]:
                        assert np.array_equal(d[k][:b], ref[k][:b])
        allrows.extend(rows)
    assert metrics == perf(allrows, n)
    return check.stats()


def landing(name, source):
    root = BASE / name
    plan = read(root / "protocol.json")
    assert plan["model"] == checksum(source)
    net = load(source)
    checks = Verify()
    first = {}
    for test, report in read(root / "metrics.json").items():
        condition, mode = test.split("_")
        folder = root / test
        raw = load(folder / "records.npz")
        rows = read(folder / "rows.json")["records"]
        assert report == aggregate(rows)
        for j, r in enumerate(rows):
            a = land(
                net,
                raw["pixels"][j],
                raw["encoders"][j],
                mode,
                condition == "combined",
                extracted=True,
            )
            assert digest(a) == r["action_hash"]
            checks.samples += 1
            if r["pair"] == 0 and r["group"] == "opposite":
                d = load(folder / f"opposite_{r['sign']:+d}.npz")
                b = land(net, d["rgb"], d["encoders"], mode, condition == "combined")
                assert np.array_equal(d["commands"], a) and np.array_equal(a, b)
                checks.physics(d, condition, r["seed"])
        segment = [(r["first_segment"], r["first_160"]) for r in rows]
        assert segment == first.setdefault(condition, segment)
    return checks.stats()


def run(opt):
    report = {}
    for k in ("pairs", "mix", "streak", "steady"):
        report[k] = fingers(k) if k in ("pairs", "mix") else longrun(k)
        print(k, report[k], flush=True)
    for k, m in [
        ("landing", "land"),
        ("chain", "chain"),
        ("turnback", "turnback"),
        ("sweep", "sweep"),
        ("tail", "tail"),
        ("arc", "arc"),
    ]:
        if (BASE / k / "metrics.json").exists():
            report[k] = landing(k, MODELS / f"pen_toss_{m}.npz")
            print(k, report[k], flush=True)
    dump(opt.out, report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=BASE / "crosscheck.json")
    run(p.parse_args())
