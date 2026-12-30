"""Unfiltered starts for the held-pen study. Enrollment ends BEFORE release."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from thumb_defer_render import checked, identical, shared_pool
from thumb_pause import PHOTO
from thumb_pause_data import MODES
from thumb_relook_audit import rows
from thumb_relook_data import REPORT, branch, pool
from thumb_relook_grasp import H, supported
from thumb_relook_rust import execute
from thumb_room_census import SUBSTEPS, census
from thumb_room_sim import earlier

ROOM = REPORT.parent / "thumb_room"
DEST = REPORT.parent / "thumb_defer"
BASE = 6320000
COUNT = 9600
CLOCKS = (0, 5, 10, 15, 20)
LENSES = ("options", "aim")
BANDS = ((30, 90), (90, 180), (180, 551))


def cases(sub, *, base=BASE, count=COUNT):
    if sub not in SUBSTEPS or count <= 0 or count % 24:
        raise ValueError("unsupported step or unbalanced cohort")
    for i in range(count // 3):
        for j, (lo, hi) in enumerate(BANDS):
            seed = base + 3 * i + j
            rng = np.random.default_rng([seed, 174])
            delay = int(rng.integers(lo, hi))
            eta = max(10, delay + int(rng.normal(0, 25)))
            yield seed, ("draft", "mix")[i % 2], MODES[(i // 2) % 4], sub, delay, eta


def camera():
    info = checked()
    if info != json.loads((ROOM / "camera.json").read_text()):
        raise RuntimeError("different image pipeline")
    return info


def reference(case):
    info = camera()
    row, _, s = execute((REPORT, case, "local"), True)
    # s.again was decided during the first release. Do not select on a
    # later successful handoff, choice of finger, or independent grade.
    reached = s.again and s.writes > s.reply + H
    if reached:
        assert supported(s.pad, s.reply)
    row.update(
        reached=int(reached),
        observation=json.dumps(
            [*s.first, int(s.choice)], separators=(",", ":"), allow_nan=False
        )
        if s.again
        else "",
    )
    return info, row


def check(c, r):
    seed, group, noise, sub, delay, eta = c
    assert (seed, sub, delay, eta) == tuple(
        int(r[k]) for k in ("seed", "sub", "delay", "eta")
    )
    assert (group, noise) == (r["group"], r["noise"])
    assert r["policy"] == "local" and int(r["hold"]) == branch(c)
    assert int(r["reply"]) == (PHOTO if branch(c) else 20) + delay
    assert r["used"] == r["stamp"] == "0"
    assert (r["outcome"] == "unknown") == (r["status"] != "launched")
    assert int(r["ok"]) == int(r["outcome"] == "success")
    if r["status"] == "launched":
        assert int(r["writes"]) == int(r["launch"]) + 1040
    again = bool(int(r["regrip"]))
    reached = again and int(r["writes"]) > PHOTO + delay + H
    assert reached == bool(int(r["reached"]))
    assert bool(r["observation"]) == again
    if again:
        assert r["hold"] == r["first"] == "1"
        a = np.array(json.loads(r["observation"]))
        assert a.shape == (5,) and np.isfinite(a).all() and a[4] in (0, 1, 2)
    return reached


def new_rows(folder, subs=SUBSTEPS, *, base=BASE, count=COUNT):
    info = json.loads((folder / "camera.json").read_text())
    assert info == json.loads((ROOM / "camera.json").read_text())
    for sub in subs:
        for c, r in zip(
            cases(sub, base=base, count=count),
            rows(folder, f"starts_{sub}.csv"),
            strict=True,
        ):
            yield c, r, check(c, r)


def inputs(folder, stage, subs=SUBSTEPS):
    if stage == "test":
        return [
            (c, np.array(json.loads(r["observation"])))
            for c, r, yes in new_rows(folder, subs)
            if yes
        ]
    if stage == "practice":
        data = (
            item
            for previous in ("practice", "calibration", "assessment")
            for item in earlier(previous)
        )
    elif stage == "cal":
        data = census(ROOM, (1, 2))
    else:
        raise ValueError("unknown cohort")
    found = []
    for c, r in data:
        if c[3] not in subs or not int(r["regrip"]):
            continue
        # The historical tables include all second grips in these cohorts.
        if not r["x"] or int(r["writes"]) <= PHOTO + c[4] + H:
            raise ValueError("cannot recover a first frame for a historical grip")
        first = np.asarray(json.loads(r["x"]))[69:74]
        assert first.shape == (5,) and np.isfinite(first).all()
        found.append((c, first))
    return sorted(found, key=lambda p: (p[0][3], p[0][0]))


def collect(
    folder, n, subs, shared=False, verify_only=False, *, base=BASE, count=COUNT
):
    folder.mkdir(exist_ok=True, parents=True)
    with (shared_pool if shared else pool)(n) as workers:
        for sub in subs:
            path = folder / f"starts_{sub}.csv"
            done = rows(folder, path.name) if path.exists() else []
            work = list(cases(sub, base=base, count=count))
            if len(done) > len(work):
                raise ValueError("unexpected rows")
            for i, r in enumerate(done):
                check(work[i], r)
            if verify_only:
                if len(done) != len(work):
                    raise ValueError("reference cohort is incomplete")
                again = workers.map(reference, work, buffersize=3 * n)
                for i, (old, (_, fresh)) in enumerate(zip(done, again, strict=True), 1):
                    identical(old, fresh)
                    if i % 200 == 0:
                        print("verified", sub, i, len(work), flush=True)
                continue
            writer = None
            with path.open("a") as out:
                for i, (info, r) in enumerate(
                    workers.map(reference, work[len(done) :], buffersize=3 * n),
                    len(done),
                ):
                    identity = folder / "camera.json"
                    if not identity.exists():
                        identity.write_text(json.dumps(info, indent=2) + "\n")
                    assert info == json.loads(identity.read_text())
                    check(
                        work[i],
                        {k: str(v) if v is not None else "" for k, v in r.items()},
                    )
                    if writer is None:
                        writer = csv.DictWriter(out, list(r), lineterminator="\n")
                        if not out.tell():
                            writer.writeheader()
                    writer.writerow(r)
                    out.flush()
                    if i == 0 or (i + 1) % 200 == 0:
                        print("source", sub, i + 1, len(work), flush=True)
            assert (
                sum(1 for _ in new_rows(folder, (sub,), base=base, count=count))
                == count
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--jobs", type=int, default=5)
    p.add_argument("--shared-camera", action="store_true")
    p.add_argument("--verify-only", action="store_true")
    p.add_argument("--sub", type=int, choices=SUBSTEPS, nargs="+", default=SUBSTEPS)
    args = p.parse_args()
    collect(args.folder, args.jobs, args.sub, args.shared_camera, args.verify_only)
