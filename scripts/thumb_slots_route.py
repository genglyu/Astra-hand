"""Fresh 634 check of a post-hoc simplification seen on 632.

R is fixed. Compare using aim directly with a choice between options and aim.
Both downstream rules still choose a return and the index action from feedback.
"""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import thumb_relook_online as online
from thumb_defer_audit import same
from thumb_defer_evidence import plain, table
from thumb_defer_fit import sha
from thumb_defer_live import HeldPort, execute
from thumb_defer_policy import choose, frozen, score
from thumb_defer_sim import Held, bundle, data, evidence, save
from thumb_defer_source import DEST as PARENT
from thumb_defer_source import LENSES, ROOM
from thumb_relook_audit import rows
from thumb_relook_data import pool
from thumb_relook_grasp import H
from thumb_room_census import SUBSTEPS
from thumb_room_evidence import effect
from thumb_room_live import digest
from thumb_room_policy import decide, finish, parameters
from thumb_room_policy import frozen as skill
from thumb_room_sim import EFFECTS, HANDOFF, STEPS
from thumb_signal_live import SAMPLE, External
from thumb_signal_trials import DEST, pairs


def branch(item):
    s = Held(*item)
    model = skill(ROOM)
    p = j = -1
    released = s.release(0)
    g = np.full((len(STEPS), len(EFFECTS)), np.nan)
    g[:, 0] = 0
    if released:
        p, _ = decide(model, "aim", s.x)
        s.handoff(parameters(model, p, s.x))
        j = finish(model, p, s.x, s.late)
        if s.transition[0]:
            g = s.results(j)
    return {
        "seed": item[0][0],
        "sub": item[0][3],
        "grid": g,
        "picks": (p, j),
        "hold": s.hold,
        "preview": s.observations[1],
        "x": s.x if released else np.full(90, np.nan),
        "late": s.late if released else np.full(179, np.nan),
        "hand": s.transition if released else np.full(len(HANDOFF), np.nan),
    }


def policy(model, x):
    # The upper cue at R does not grant a later release in this comparison.
    return choose(score(model, 0, x), 0, 0)


class Now(External):
    def __init__(self, model):
        super().__init__(lambda t: t == 0)
        self.model = model

    def tick(self, s, t, d):
        super().tick(s, t, d)
        if t == s.reply + H:
            x = evidence(s, np.r_[s.first, s.choice], s.reply, t)
            self.chosen = 1 if self.model is None else int(policy(self.model, x))
            s.method = LENSES[self.chosen]
            self.readout = digest(x)


def replay(job):
    item, parent, route, speed = job
    c, first = item
    use = route == "choose"
    s = HeldPort(c, skill(ROOM), "options", revision=510 + int(use))
    s.intercept = Now(frozen(parent) if use else None)
    with patch.object(online, "visual", return_value=first[:4]) as view:
        result = execute(c, s, route, speed)
        view.assert_called_once()
    assert s.choice == first[4] and result["wait"] == 0
    return result | {"at_r": s.intercept.readout, "first": digest(first)}


def probes(work, parent):
    for sub in SUBSTEPS:
        sample = [item for item in work if item[0][3] == sub][:SAMPLE]
        assert len(sample) == SAMPLE
        for item in sample:
            for route in ("aim", "choose"):
                for speed in STEPS:
                    yield item, parent, route, speed


def collect(folder, parent, jobs):
    work = pairs(folder)
    with pool(jobs) as workers:
        chunks = []
        for start in range(0, len(work), 32):
            part = folder / "parts" / f"route_{start:05d}.npz"
            group = work[start : start + 32]
            if not part.exists():
                save(part, **bundle(list(workers.map(branch, group))))
            d = data(part)
            np.testing.assert_array_equal(
                np.c_[d["seed"], d["sub"]], [(c[0], c[3]) for c, _ in group]
            )
            chunks.append(d)
            print("route", start + len(group), len(work), flush=True)
        z = {k: np.concatenate([p[k] for p in chunks]) for k in chunks[0]}
        save(
            folder / "route.npz",
            **z,
            prior=sha(ROOM / "policy.json"),
            effects=EFFECTS,
            steps=STEPS,
        )
        table(
            folder / "route_live.csv", list(workers.map(replay, probes(work, parent)))
        )


def check_live(folder, parent, d, b, k):
    work = pairs(folder)
    idx = {(c[0], c[3]): i for i, (c, _) in enumerate(work)}
    lines = rows(folder, "route_live.csv")
    for job, row in zip(probes(work, parent), lines, strict=True):
        (c, first), _, route, speed = job
        i = idx[c[0], c[3]]
        aim = 1 if route == "aim" else k[i]
        assert row["profile"] == route and int(row["method"]) == aim
        assert row["at_r"] == digest(d["preview"][i, 1]) and row["first"] == digest(
            first
        )
        assert (int(row["seed"]), int(row["sub"]), int(row["delta"])) == (
            c[0],
            c[3],
            speed,
        )
        assert row["wait"] == "0" and row["captured"] == "0"
        p, j = b["picks"][i] if aim else d["picks"][i, 0]
        same(row["program"], None if p < 0 else p)
        same(row["finger"], None if j < 0 else j)
        values = b["grid"][i] if aim else d["grid"][i, 0, 0]
        for key, v in zip(EFFECTS, values[STEPS.index(speed)], strict=True):
            same(row[key], None if np.isnan(v) else v)
        if p >= 0:
            assert row["early"] == digest(d["x"][i, 0])
            assert row["late"] == digest(b["late"][i] if aim else d["late"][i, 0])
    return {"trials": len(lines), "writes": sum(int(r["writes"]) for r in lines)}


def score_group(grid, preferred, seed):
    n = len(preferred)
    opts, aim = grid[:, 0], grid[:, 1]
    chosen = grid[np.arange(n), preferred]
    output = {"n": n, "chosen_aim": preferred.sum()}
    for name, arm in (("options", opts), ("aim", aim), ("choose", chosen)):
        output[name] = {
            "three": (arm[..., 0] == 1).all(1).sum(),
            "nominal": (arm[:, 0, 0] == 1).sum(),
            "unknown": np.isnan(arm[:, 0, 1]).sum(),
            "limit": (arm[..., 1] == 0).any(1).sum(),
        }
    for j, (tag, base) in enumerate((("choose", chosen), ("options", opts))):
        x, y = aim[..., 0] == 1, base[..., 0] == 1
        output["aim_vs_" + tag] = effect(x.all(1), y.all(1), seed + j) | {
            "lost_any": (y & ~x).any(1).sum(),
            "added_limit": ((aim[..., 1] == 0) & (base[..., 1] != 0)).any(1).sum(),
        }
    return output


def audit(folder, parent, physics=False):
    d = data(folder / "cues.npz")
    b = data(folder / "route.npz")
    assert b["prior"] == sha(ROOM / "policy.json")
    np.testing.assert_array_equal(b["effects"], EFFECTS)
    np.testing.assert_array_equal(b["steps"], STEPS)
    for name in ("seed", "sub"):
        np.testing.assert_array_equal(b[name], d[name])
    assert np.all(b["seed"] // 10000 == 634)
    for name in ("preview", "x", "hold"):
        np.testing.assert_array_equal(b[name], d[name][:, int(name == "preview")])
    same_action = (b["picks"] == d["picks"][:, 0]).all(-1)
    np.testing.assert_array_equal(b["grid"][same_action], d["grid"][same_action, 0, 0])
    assert b["hand"].shape == (len(b["seed"]), len(HANDOFF))
    issued = b["hand"][:, 0] == 1
    valid = (
        issued & (b["hand"][:, 1] == 1) & (b["hold"][:, 3] == 1) & (d["history"] == 1)
    )
    np.testing.assert_array_equal(
        b["grid"][..., 0] == 1, valid[:, None] & (b["grid"][..., 1:5] == 1).all(-1)
    )
    model = frozen(parent)
    selected = policy(model, b["preview"])
    grid = np.stack((d["grid"][:, 0, 0], b["grid"]), axis=1)
    out = {
        "scope": "634. On time only. Frozen comparison after seeing 632.",
        "hashes": {
            name: sha(folder / name)
            for name in ("route.npz", "route_live.csv", "cues.npz")
        },
        "parent_policy": sha(parent / "policy.json"),
        "live": check_live(folder, parent, d, b, selected),
        "sub": {},
    }
    for sub in SUBSTEPS:
        ix = b["sub"] == sub
        report = score_group(grid[ix], selected[ix], 500321 + sub * 10)
        before = d["hand"][:, 0]
        report["aim_vs_choose"]["new_invalid"] = (
            ix
            & (selected == 0)
            & issued
            & (b["hand"][:, 1] == 0)
            & ~((before[:, 0] == 1) & (before[:, 1] == 0))
        ).sum()
        out["sub"][str(sub)] = report
        if physics:
            group = np.flatnonzero(ix)
            i = group[len(group) // 2]
            for key, value in branch(pairs(folder)[i]).items():
                np.testing.assert_array_equal(b[key][i], value)
        print("route", sub, report["aim_vs_choose"], flush=True)
    return (json.dumps(out, default=plain, indent=2, allow_nan=False) + "\n").encode()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path, nargs="?", default=DEST)
    p.add_argument("--parent", type=Path, default=PARENT)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--run", action="store_true")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--physics", action="store_true")
    args = p.parse_args()
    if args.run:
        collect(args.folder, args.parent, args.jobs)
    raw = audit(args.folder, args.parent, args.physics)
    dst = args.folder / "route.json"
    if args.verify:
        if dst.read_bytes() != raw:
            raise ValueError("different route verdict")
    else:
        dst.write_bytes(raw)
