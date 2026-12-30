"""Independent execution through the Weftlark Rust port, from the initial pose.

Start and score each run without supplying the physical fork, prior observation
vector, actions or branch scores to the controller. Compare only afterwards.
"""

import argparse
import csv
import json
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np
from thumb_pause import DECIDE, reference
from thumb_pause_data import SHIFTS, N, grade, trial
from thumb_pause_online import Veto
from thumb_relook_audit import rows
from thumb_relook_data import REPORT, local, pool
from thumb_relook_fit import feature
from thumb_relook_grasp import check
from thumb_relook_online import Controller, learned
from thumb_relook_pair import inputs
from thumb_relook_reflex import LEAD, feedback
from thumb_relook_rust import SCALE, Port, integers, limits, pack, platform
from thumb_room_census import SUBSTEPS, camera_check, reached
from thumb_room_compact import AT_REPLY
from thumb_room_grid import dataset
from thumb_room_motion import LENGTH, path, prepare, strike
from thumb_room_policy import (
    METHODS,
    choices,
    compact,
    decide,
    finish,
    frozen,
    parameters,
)
from thumb_room_sim import EFFECTS, STEPS, trajectory_length

LIVE = ("old", "plain", "pose", "options", "compact")


class PracticePort(Port):
    def __init__(self, case, model, method, *, revision=None):
        proposed = np.empty((N, 22))
        proposed[:DECIDE] = reference()[:DECIDE]
        # Same sensing and veto rules, separate identity for each simulation.
        Controller.__init__(self, case, learned(REPORT), proposed)
        self.study = model
        self.method = method
        self.views = False
        self.pair = self.intercept = None
        self.output = np.empty_like(proposed)
        self.writes = 0
        self.end = self.x = self.late = None
        self.snapshot = None
        self.program = self.finger = None
        self.lib = platform()
        if revision is None:
            revision = 101 + METHODS.index(method)
        if not self.lib.begin_release(*map(pack, limits()), revision):
            raise RuntimeError("Weftlark did not accept this release")

    def on_release(self, t):
        if not self.again:
            super().on_release(t)
            return
        summary = local(self, self.start)
        if self.method == "compact":
            # The small selector does not need the 16 previous action scores.
            self.x = np.r_[feature(summary, self.first, self.choice), np.zeros(16)]
        else:
            self.x = inputs(self.model["return"], summary, self.first, self.choice)[0]
        self.program, self.finger = decide(self.study, self.method, self.x)
        coeff = parameters(self.study, self.program, self.x)
        new = prepare(self.base, coeff)
        if self.finger is not None:
            new = strike(new, self.finger)
        self.install(new, t)

    def select_finger(self):
        return finish(self.study, self.program, self.x, self.late)

    def __call__(self, t, m, d):
        super().__call__(t, m, d)
        # A passive copy only. It cannot set a target or bypass any of the
        # later support checks. The regular 12-input decision still runs at +40.
        if self.method == "compact" and t >= DECIDE and self.hold and t == self.reply:
            assert self.photo + 9 <= t
            self.snapshot = np.r_[
                self.pad[self.photo : self.photo + 10].mean(0), self.first[:3]
            ]
        if self.x is not None and self.finger is None and t == self.launch - LEAD:
            self.late = feedback(self.encoder[: t + 1], self.pad[: t + 1], t)
            self.finger = self.select_finger()
            # The current tick was already emitted. No command before launch
            # may change even when the last decision is made with new evidence.
            z = strike(self.base, self.finger)
            self.install(z, t + 1)


def execute(c, model, method, delta, *, keep=False):
    if delta not in STEPS:
        raise ValueError("unexpected live perturbation")
    seed, group, _noise, sub, _delay, _eta = c
    s = PracticePort(c, model, method)
    sides = np.empty((N * sub, 2))
    tr = None

    def plant(t, m, d):
        s(t, m, d)
        if t >= DECIDE and t == s.launch:
            d.qvel[23] += delta / 1000

    try:
        r, tr = trial(
            ("refined", group, seed, sub, -1),
            True,
            targets=s.output,
            servo=plant,
            sides=sides,
            finished=s.finished,
            prefix_ms=N - 1150,
        )
    except Veto as e:
        status = str(e)
        effect = dict.fromkeys(EFFECTS, "")
        effect["ok"] = 0
        restored = ""
    else:
        assert s.end == s.writes == len(tr["ctrl"])
        a = grade(c, s.hold, SHIFTS[s.choice], r, tr, s, sides)
        if s.again:
            check(a, tr, sides, s, s.reply, sub)
        history = int(
            a["ready"]
            and a["restored"]
            and a["contact_ok"]
            and (not s.hold or a["clamped"])
            and (not s.again or (a["sensed"] and a["again"]))
        )
        verdict = s.lib.finish(
            int(a["turn"] and a["solo"] and a["stable"]), int(a["safe"]), history, True
        )
        if verdict != a["ok"]:
            raise RuntimeError("independent result differs from Weftlark assessment")
        status = "launched"
        a["travel"] = trajectory_length(tr["q"][(s.launch - LENGTH) * sub :])
        effect = {k: a[k] for k in EFFECTS}
        restored = a["restored"]
    row = {
        "seed": seed,
        "sub": sub,
        "method": method,
        "delta": delta,
        "status": status,
        "writes": s.writes,
        "first": int(s.first is not None),
        "extra": int(s.asked),
        "used": int(s.used),
        "regrip": int(s.again),
        "decision": s.start + 40 if s.x is not None else "",
        "late": s.launch - LEAD if s.late is not None else "",
        "launch": s.launch if tr is not None else "",
        "program": s.program,
        "finger": s.finger,
        "restored": restored,
        **effect,
    }
    return (row, s, tr) if keep else (row, s)


def digest(x):
    if x is None:
        return ""
    return sha256(np.asarray(x, dtype="<f8", order="C").tobytes()).hexdigest()


@lru_cache
def identity(folder):
    return json.loads((folder / "camera.json").read_text()), sha256(
        (folder / "policy.json").read_bytes()
    ).hexdigest()


def evidence(method, x, late):
    return {
        "early_sha256": digest(compact(x) if method == "compact" else x),
        "late_sha256": digest(late),
    }


def run(job):
    folder, c, method, delta = job
    camera, model_id = identity(folder)
    assert camera_check() == camera
    m = frozen(folder)
    row, s = execute(c, m, method, delta)
    if method == "compact":
        np.testing.assert_array_equal(s.snapshot, compact(s.x)[list(AT_REPLY)])
    row.update(
        snapshot_ms=s.reply if s.snapshot is not None else "",
        snapshot_sha256=digest(s.snapshot),
    )
    q = path(c[4], parameters(m, s.program, s.x), s.finger)
    np.testing.assert_array_equal(s.output[: s.writes], integers(q[: s.writes]) / SCALE)
    return row | {"policy_sha256": model_id} | evidence(method, s.x, s.late)


def edition(folder, nominee=False):
    """The calibration winner gets a separate trace after selection.

    Keep the prespecified study and its capture order unchanged.
    """
    if nominee:
        method = frozen(folder)["selected"]
        if method != "aim":
            raise ValueError(
                "different calibration result, review the supplemental plan"
            )
        return "live_nominee.csv", (method,)
    return "live.csv", LIVE


def plan(folder, through=SUBSTEPS[-1], methods=LIVE):
    """Schedule only from the census. Do not open the branch or score tables."""
    subs = SUBSTEPS[: SUBSTEPS.index(through) + 1]
    for c, _ in reached(folder, subs):
        for name in methods:
            for d in STEPS:
                yield folder, c, name, d


def trials(folder, methods=LIVE):
    data = dataset(folder, "assessment")
    bank = frozen(folder)
    catalog = {k: choices(bank, k, data) for k in methods}
    for i, (c, prior) in enumerate(reached(folder)):
        for name in methods:
            p, j = catalog[name][i]
            for k, d in enumerate(STEPS):
                yield (
                    (folder, c, name, d),
                    (
                        prior,
                        p,
                        j,
                        data["x"][i],
                        data["late"][i, p],
                        data["hand"][i, p],
                        data["grid"][i, p, j, k],
                    ),
                )


def order(job, row):
    folder, c, method, delta = job
    assert (int(row["seed"]), int(row["sub"]), row["method"], int(row["delta"])) == (
        c[0],
        c[3],
        method,
        delta,
    )
    if folder is not None:
        assert row["policy_sha256"] == identity(folder)[1]


def verify(job, expected, row, x=None, late=None):
    order(job, row)
    folder, _, method, _ = job
    prior, p, j, early, signal, transition, effects = expected
    assert (int(row["program"]), int(row["finger"])) == (p, j)
    assert row["first"] == row["regrip"] == "1" and row["extra"] == row["used"] == "0"
    launch = int(prior["reply"]) + 220
    assert int(row["decision"]) == launch - 80
    if method in ("old", "raw_pose", "fixed", "early", "compact"):
        assert not row["late"] and late is None
    else:
        assert int(row["late"]) == launch - LEAD
        if x is not None:
            np.testing.assert_array_equal(late, signal)
    if x is not None:
        take = compact if method == "compact" else np.asarray
        np.testing.assert_array_equal(take(x), take(early))
    if folder is not None:
        if method == "compact":
            assert int(row["snapshot_ms"]) == int(prior["reply"]) == launch - 220
            assert row["snapshot_sha256"] == digest(compact(early)[list(AT_REPLY)])
        else:
            assert not row["snapshot_ms"] and not row["snapshot_sha256"]
        ref = evidence(method, early, signal if row["late"] else None)
        assert all(row[k] == v for k, v in ref.items())
    if transition[0]:
        assert row["status"] == "launched" and int(row["launch"]) == launch
        assert (
            int(row["writes"]) == launch + 1040
            and int(row["restored"]) == transition[1]
        )
        np.testing.assert_array_equal([float(row[k]) for k in EFFECTS], effects)
    else:
        assert (
            row["status"] == "support"
            and row["launch"] == ""
            and int(row["writes"]) == launch
        )
        assert row["ok"] == "0" and row["restored"] == ""
        assert all(row[k] == "" for k in EFFECTS[1:])


def check_all(folder, nominee=False):
    name, methods = edition(folder, nominee)
    results = rows(folder, name)
    for (job, expected), row in zip(trials(folder, methods), results, strict=True):
        verify(job, expected, row)
    print("matched", name, len(results))


def collect(folder, n, through, nominee=False):
    name, methods = edition(folder, nominee)
    table = list(plan(folder, through, methods))
    path_out = folder / name
    done = rows(folder, path_out.name) if path_out.exists() else []
    for i, row in enumerate(done):
        order(table[i], row)
    with pool(n) as w, path_out.open("a") as out:
        writer = None
        for i, row in enumerate(
            w.map(run, table[len(done) :], buffersize=n * 3),
            len(done),
        ):
            order(table[i], row)
            if writer is None:
                writer = csv.DictWriter(out, list(row), lineterminator="\n")
                if not out.tell():
                    writer.writeheader()
            writer.writerow(row)
            out.flush()
            if i % 100 == 0:
                print("live", i, len(table), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--jobs", type=int, default=5)
    p.add_argument("--run", action="store_true")
    p.add_argument(
        "--nominee",
        action="store_true",
        help="separate supplemental check of the calibration winner",
    )
    p.add_argument(
        "--through",
        type=int,
        choices=SUBSTEPS,
        default=SUBSTEPS[-1],
        help="capture a complete prefix of substeps while the later census runs",
    )
    p.add_argument(
        "--capture-only",
        action="store_true",
        help="record live evidence independently, verify later with the completed grid",
    )
    a = p.parse_args()
    if a.through != SUBSTEPS[-1] and not a.capture_only:
        p.error("partial captures are not a verification")
    if a.run or a.capture_only:
        collect(a.folder, a.jobs, a.through, a.nominee)
    if not a.capture_only:
        check_all(a.folder, a.nominee)
