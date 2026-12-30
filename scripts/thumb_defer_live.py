"""Fresh simulation from physical rest with a sole Weftlark writer on every tick.

PracticePort already samples the 22 encoders and three pads. The intercept
hook runs inside that port after sensing and before the current command is
authorized. It can change a future release, never an emitted setpoint.
"""

import argparse
import csv
import itertools
import json
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np
from thumb_defer_folds import VARIANTS
from thumb_defer_policy import (
    CAMERA,
    EARLY,
    FULL,
    STEP,
    Review,
    Setting,
    Supervisor,
    frozen,
    request,
)
from thumb_defer_render import identical, shared_pool
from thumb_defer_render import image as visual
from thumb_defer_sim import data, evidence, schedule
from thumb_defer_source import CLOCKS, LENSES, ROOM, camera, inputs, new_rows
from thumb_pause import DECIDE, PHOTO, reference
from thumb_pause_data import SHIFTS, N, grade, trial
from thumb_pause_fit import frame
from thumb_pause_online import Veto
from thumb_relook_audit import rows
from thumb_relook_data import EARLY as RETURN_CHECK
from thumb_relook_data import REPORT, pool
from thumb_relook_grasp import H, check
from thumb_relook_online import Controller, learned
from thumb_relook_reflex import LEAD, feedback
from thumb_relook_rust import SCALE, Port, integers, limits, pack, platform
from thumb_room_live import PracticePort, digest, identity
from thumb_room_motion import strike
from thumb_room_policy import frozen as previous
from thumb_room_sim import EFFECTS, STEPS, trajectory_length

PROFILES = {
    "gain": (Setting(), 20, True),
    "local": (Setting(gate="off"), None, False),
    "denied": (Setting(), 20, False),
    "silent": (Setting(), None, False),
    "last": (Setting(park=True), 25, True),
    "expired": (Setting(park=True), 26, True),
    "now": (Setting(ask_at=0, read_at=0), 20, True),
    "photo": (Setting(gate="off", cap=FULL, camera=True), None, False),
    "ready": (Setting(gate="off", cap=FULL), None, False),
    "all_last": (Setting(gate="all", park=True), 25, True),
    "all_expired": (Setting(gate="all", park=True), 26, True),
    "risk": (Setting(gate="risk"), 20, True),
    "baseline": (Setting(gate="off", cap=0, options=True), None, False),
    **{variant: (Setting(), 20, True) for variant in VARIANTS},
}
tickets = itertools.count(1)
TRANSFER = ("practiced", "camera", "original")
REPLIES = {f"excluded_{name}": PROFILES[name] for name in ("denied", "last", "expired")}
SCENARIOS = PROFILES | REPLIES


class HeldPort(PracticePort):
    """Use distinct release identities without changing the archived room source."""

    def __init__(self, case, model, method, *, revision):
        proposed = np.empty((N, 22))
        proposed[:DECIDE] = reference()[:DECIDE]
        Controller.__init__(self, case, learned(REPORT), proposed)
        self.study, self.method = model, method
        self.views = False
        self.pair = self.intercept = None
        self.output = np.empty_like(proposed)
        self.writes = 0
        self.end = self.x = self.late = None
        self.program = self.finger = None
        self.lib = platform()
        if not self.lib.begin_release(*map(pack, limits()), revision):
            raise RuntimeError("Weftlark rejected the held trial")


class Required(Review):
    """A separate task, with ten milliseconds required in advance."""

    def decide(self, t, signal, view=None):
        if self.closed or t not in (0, 5, CAMERA) or self.setup.cap != CAMERA:
            raise ValueError("wrong phase")
        self.trace.append((t, CAMERA, CAMERA, 0))
        if t == 0:
            self.captured = self.setup.camera
        if t < CAMERA:
            return None
        self.closed = True
        self.released = t
        return 0


class TrainedFinger(HeldPort):
    def select_finger(self):
        from thumb_defer_transfer import decide_finger

        p = self.intercept
        review = p.review
        if review.released != CAMERA:
            raise ValueError("the new strike requires the timed release")
        review.seen = p.view is not None
        return int(decide_finger(review.model, self.x, self.program, self.late, p.view))

    def __call__(self, t, m, d):
        Port.__call__(self, t, m, d)
        if self.x is not None and self.finger is None and t == self.launch - LEAD:
            self.late = feedback(self.encoder[: t + 1], self.pad[: t + 1], t)
            self.finger = self.select_finger()
            self.install(strike(self.base, self.finger), t + 1)


class Pending:
    def __init__(self, model, setting, submit, take, review=Review):
        self.review = review(model, setting, next(tickets))
        self.submit, self.take = submit, take
        self.readings = []
        self.view = None
        self.chosen = None

    def tick(self, s, t, d):
        a = self.review
        r = s.reply + H
        elapsed = t - r
        if elapsed < EARLY:
            return
        if a.closed:
            # A missing handoff at +40 is a veto. It is never "repaired"
            # with the benefit of observations obtained after that check.
            if t == s.start + RETURN_CHECK and s.x is None:
                raise Veto("release")
            return
        if elapsed > 0 and s.pad[t, 1:].min() <= 0.02:
            a.stop()
            raise Veto("extension")
        if elapsed in (EARLY, *CLOCKS):
            signal = evidence(s, np.r_[s.first, s.choice], s.reply, t)
            self.readings.append(signal)
            if elapsed in (EARLY, 0) and a.trigger(elapsed, signal):
                self.submit(a.ticket, elapsed)
        a.receive(elapsed, self.take(elapsed))
        if elapsed not in CLOCKS:
            return
        if s.start != t:
            raise ValueError("scheduled release mismatch")
        self.chosen = a.decide(
            elapsed, signal, self.view if elapsed >= CAMERA else None
        )
        if elapsed == 0 and a.captured:
            pixels = visual(d.qpos.copy(), s.seed + 17000000)
            if pixels[0] is not None:
                self.view = frame(pixels)
        if self.chosen is None:
            # Install just the next five milliseconds of additional hold.
            s.install(schedule(s.delay, elapsed + STEP), t)
            s.start = t + STEP
        else:
            s.method = LENSES[self.chosen]


def run(c, model, name, delta, *, keep=False):
    if delta not in STEPS:
        raise ValueError("unknown intervention")
    if name in TRANSFER:
        setting, lag, permit = (
            Setting(gate="off", cap=CAMERA, camera=name == "camera"),
            None,
            False,
        )
        port = HeldPort if name == "original" else TrainedFinger
        review, revision = Required, 301 + TRANSFER.index(name)
    else:
        setting, lag, permit = SCENARIOS[name]
        port, review, revision = HeldPort, Review, 201 + list(SCENARIOS).index(name)
    server = Supervisor(lag, permit)
    p = Pending(model, setting, server.submit, server.take, review)
    s = port(c, previous(ROOM), "options", revision=revision)
    s.intercept = p
    result = execute(c, s, name, delta, keep=keep)
    assert server.count == int(p.review.sent is not None)
    return result


def execute(c, s, name, delta, *, keep=False):
    """Common physical replay and independent scoring of a held start."""
    if delta not in STEPS:
        raise ValueError("unknown intervention")
    seed, group, _, sub, delay, _ = c
    p = s.intercept
    a = p.review
    setting = a.setup
    sides = np.empty((N * sub, 2))
    r = PHOTO + delay + H
    tr = None
    span = minimum = restored = ""

    def plant(t, m, d):
        s(t, m, d)
        if t >= DECIDE and t == s.launch:
            d.qvel[23] += delta / 1000

    try:
        score, tr = trial(
            ("refined", group, seed, sub, -1),
            True,
            targets=s.output,
            servo=plant,
            sides=sides,
            finished=s.finished,
            prefix_ms=N - 1150,
        )
    except Veto as e:
        a.stop()
        status = str(e)
        outcome = dict.fromkeys(EFFECTS, "")
        outcome["ok"] = 0
    else:
        assert (
            s.again
            and s.end == s.writes == len(tr["ctrl"]) <= N
            and s.start == r + a.released
        )
        z = grade(c, s.hold, SHIFTS[s.choice], score, tr, s, sides)
        check(z, tr, sides, s, s.reply, sub)
        i, j = (r - 25) * sub, s.start * sub
        minimum = float(sides[i:j].min())
        span = float(np.linalg.norm(np.ptp(tr["q"][i : j + 1, 22:25], axis=0)) * 1e3)
        assert s.pad[r - 24 : s.start + 1, 1:].min() > 0.02
        retained = int(minimum > 0.005 and span < 1)
        history = int(
            z["ready"]
            and z["restored"]
            and z["contact_ok"]
            and z["clamped"]
            and z["sensed"]
            and z["again"]
            and retained
        )
        verdict = s.lib.finish(
            int(z["turn"] and z["solo"] and z["stable"]), int(z["safe"]), history, True
        )
        z["ok"] *= retained
        if verdict != z["ok"]:
            raise ValueError("Weftlark and independent result differ")
        status = "launched"
        restored = z["restored"]
        z["travel"] = trajectory_length(tr["q"][r * sub :])
        outcome = {k: z[k] for k in EFFECTS}
    assert s.again and a.closed and s.first is not None and not s.asked
    assert a.released is None or a.released <= setting.cap or a.permit
    np.testing.assert_array_equal(
        s.output[: s.writes], integers(s.commands[: s.writes]) / SCALE
    )
    row = {
        "seed": seed,
        "sub": sub,
        "profile": name,
        "delta": delta,
        "r": r,
        "writes": s.writes,
        "status": status,
        "sent": a.sent,
        "arrived": a.arrived,
        "permit": int(a.permit),
        "wait": a.released,
        "method": p.chosen,
        "captured": int(a.captured),
        "used": int(a.seen),
        "trace": json.dumps(a.trace, separators=(",", ":")),
        "program": s.program,
        "finger": s.finger,
        "min_n": minimum,
        "span_mm": span,
        "restored": restored,
        **outcome,
        "signal": digest(p.readings),
        "frame": digest(p.view),
        "early": digest(s.x),
        "late": digest(s.late),
        "output": digest(s.output[: s.writes]),
    }
    if keep and tr is not None:
        tr["sides"] = sides[: len(tr["v"])]
    return (row, s, tr) if keep else row


@lru_cache
def edition(folder, name):
    if name in REPLIES:
        return edition(folder, "excluded")
    if name == "original":
        return None, sha256((ROOM / "policy.json").read_bytes()).hexdigest()
    if name in TRANSFER or name in VARIANTS:
        path = "transfer" if name in TRANSFER else name
        buf = (folder / f"{path}.json").read_bytes()
        m = json.loads(buf)
        if name in VARIANTS and m["variant"] != name:
            raise ValueError("variant mismatch")
        return m, sha256(buf).hexdigest()
    return frozen(folder), identity(folder)[1]


def job(work):
    folder, c, name, delta = work
    info, _ = identity(folder)
    model, model_id = edition(folder, name)
    if info != camera():
        raise ValueError("rendering pipeline changed")
    return run(c, model, name, delta) | {"model": model_id}


def tasks(folder, transfer=False, through=4):
    # The front of this list is independent of later step cohorts. The final
    # run always verifies the entire prefix before resuming.
    if through not in (1, 2, 4):
        raise ValueError("invalid step")
    work = inputs(folder, "test", tuple(s for s in (1, 2, 4) if s <= through))
    if transfer:
        for c, _ in work:
            for name in TRANSFER:
                for delta in STEPS:
                    yield folder, c, name, delta
        return
    for c, _ in work:
        for name in ("baseline", "gain", "excluded"):
            for delta in STEPS:
                yield folder, c, name, delta
    if through != 4:
        return
    # Include reservations made at -20 which fail the pad test at 0.
    for c, row, reached in new_rows(folder):
        if not reached and int(row["regrip"]):
            for name in ("gain", "excluded"):
                yield folder, c, name, 0
    # An outcome-independent diagnostic set for deadline and frame conditions.
    for sub in (1, 2, 4):
        group = [c for c, _ in inputs(folder, "test", (sub,))]
        for c in group[:16]:
            for name in list(PROFILES)[1:]:
                if name not in ("excluded", "baseline"):
                    yield folder, c, name, 0
    # Simulate both sides of the permission deadline for *every* request.
    # Filter on the -20 ms reading alone. Never filter on whether the arm
    # changed its plan or whether a later speed test happened to pass.
    d = data(folder / "test.npz")
    asked = request(edition(folder, "excluded")[0], EARLY, d["signal"][:, 0], "gain")
    for i, ((c, _), yes) in enumerate(zip(work, asked, strict=True)):
        assert (c[0], c[3]) == (d["seed"][i], d["sub"][i])
        if yes:
            for name in REPLIES:
                for delta in STEPS:
                    yield folder, c, name, delta


def order(work, row):
    folder, c, name, delta = work
    if (int(row["seed"]), int(row["sub"]), row["profile"], int(row["delta"])) != (
        c[0],
        c[3],
        name,
        delta,
    ) or row["model"] != edition(folder, name)[1]:
        raise ValueError("archived run is from a different edition")


def collect(folder, n, workers, transfer=False, through=4, recheck=False):
    work = list(tasks(folder, transfer, through))
    file = folder / ("live_transfer.csv" if transfer else "live.csv")
    old = rows(folder, file.name) if file.exists() else []
    if len(old) > len(work):
        raise ValueError("saved runs extend beyond requested cohort")
    for i, r in enumerate(old):
        order(work[i], r)
    if recheck:
        again = workers.map(job, work[: len(old)], buffersize=3 * n)
        for i, (saved, actual) in enumerate(zip(old, again, strict=True), 1):
            identical(saved, actual)
            if i % 100 == 0 or i == len(old):
                print("verified", file.name, i, len(old), flush=True)
    with file.open("a") as out:
        writer = None
        for i, r in enumerate(
            workers.map(job, work[len(old) :], buffersize=3 * n), len(old)
        ):
            order(work[i], r)
            if writer is None:
                writer = csv.DictWriter(out, list(r), lineterminator="\n")
                if not out.tell():
                    writer.writeheader()
            writer.writerow(r)
            out.flush()
            if not i or (i + 1) % 100 == 0 or i + 1 == len(work):
                print("live", i + 1, len(work), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--jobs", type=int, default=5)
    batch = p.add_mutually_exclusive_group()
    batch.add_argument("--transfer", action="store_true")
    batch.add_argument("--both", action="store_true")
    p.add_argument("--shared-camera", action="store_true")
    p.add_argument("--recheck", action="store_true")
    p.add_argument("--through", type=int, choices=(1, 2, 4), default=4)
    a = p.parse_args()
    with (shared_pool if a.shared_camera else pool)(a.jobs) as workers:
        for transfer in (False, True) if a.both else (a.transfer,):
            collect(a.folder, a.jobs, workers, transfer, a.through, a.recheck)
