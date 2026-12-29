"""Re-run from the physical start with 25 inputs and 22 integer setpoints through Weftlark."""

import argparse
import csv
import ctypes as ct
from functools import lru_cache
from pathlib import Path

import numpy as np
from thumb_attention_trials import Joints, Reply
from thumb_pause import DECIDE, PHOTO, plan, reference
from thumb_pause_data import SHIFTS, N, grade, trial
from thumb_pause_online import Veto
from thumb_relook_actions import BANK, apply
from thumb_relook_data import jobs, pool
from thumb_relook_grasp import check, regrip
from thumb_relook_online import Controller, learned
from thumb_relook_return import UNIVERSAL
from thumb_trials import template

SCALE = 10**9
MODES = ("previous", "local", "full")
REVISIONS = MODES + ("diagnostic", "always_late")
CUE = ("cue_blind", "cue_ask", "cue_all")
MOTOR = ("first_pad", "first_motor", "early_motor", "gate_motor")
PAIR = ("pair_additive", "pair_joint", "pair_calibrated")
PROFILES = (
    REVISIONS
    + ("lagged", "matched")
    + CUE
    + MOTOR
    + ("intercept", "value_motor")
    + PAIR
)
LIB = (
    Path(__file__).resolve().parents[1]
    / "deploy/thumb_gate/target/release/libthumb_gate.so"
)


class Touch(ct.Structure):
    _fields_ = [("mn", ct.c_int32 * 3)]


def integers(v):
    q = np.rint(np.asarray(v) * SCALE)
    if not (np.isfinite(q).all() and np.abs(q).max() < 2**31):
        raise ValueError("invalid angle")
    return q.astype(np.int32)


def pack(q):
    assert q.dtype == np.int32 and q.shape == (22,)
    return Joints.from_buffer_copy(q.copy())


@lru_cache
def limits():
    lo, hi = integers(template().actuator_ctrlrange.T)
    paths = []
    for s in SHIFTS:
        paths.append(plan(False, 40, s))
        for b in BANK:
            paths.append(apply(plan(True, 100, s), b, PHOTO + 100))
    for b in BANK:
        paths.append(apply(regrip(100, UNIVERSAL), b, PHOTO + 200))
    u = [integers(p).astype(np.int64) for p in paths]
    # This is the command envelope of the loaded library, not a device speed limit.
    step = np.maximum(1, np.max([np.abs(np.diff(x, axis=0)).max(0) for x in u], axis=0))
    if (step >= 2**31).any() or any((x < lo).any() or (x > hi).any() for x in u):
        raise ValueError("bad command library")
    return lo, hi, integers(reference()[0]), step.astype(np.int32)


@lru_cache
def platform():
    lib = ct.CDLL(str(LIB))
    lib.begin_release.argtypes = [Joints] * 4 + [ct.c_uint32]
    lib.begin_release.restype = ct.c_bool
    lib.release_tick.argtypes = [ct.c_uint32, Joints, Touch, Joints, ct.c_bool]
    lib.release_tick.restype = Reply
    lib.release_veto.argtypes = [ct.c_uint32]
    lib.release_veto.restype = ct.c_bool
    lib.finish.argtypes = [ct.c_int32] * 3 + [ct.c_bool]
    lib.finish.restype = ct.c_int32
    return lib


class Port(Controller):
    sense_until = N - 1

    def __init__(self, folder, case, mode):
        proposed = np.empty((N, 22))
        proposed[:DECIDE] = reference()[:DECIDE]
        cue = {
            "early_motor": "cue_all",
            "gate_motor": "cue_ask",
            "value_motor": "cue_blind",
        }.get(mode, mode)
        super().__init__(
            case,
            None if mode == "previous" or cue in CUE else learned(folder),
            proposed,
        )
        if cue in CUE:
            from thumb_relook_cue import Cue, load

            self.cue = Cue(load(folder), cue)
        if mode == "value_motor":
            from thumb_relook_value import ValueCue

            self.cue = ValueCue(folder)
        if mode in MOTOR or mode == "value_motor":
            from thumb_relook_motor import selector

            self.flick_only = selector(
                folder, "gate_motor" if mode == "value_motor" else mode
            )
        self.views = mode not in ("local", "intercept", *PAIR)
        self.pair = None
        self.composition = None
        if mode in PAIR:
            from thumb_relook_pair import policy

            self.pair = (policy(folder), mode.removeprefix("pair_"))
        self.intercept = None
        if mode == "intercept":
            from thumb_relook_catch_fit import Intercept

            self.intercept = Intercept(folder, self.seed)
        self.force_late = mode == "always_late"
        if mode == "lagged":
            self.lag += 1
        self.capture_supplement = mode != "matched"
        if mode == "diagnostic":
            from thumb_relook_exam import review

            self.review = review(folder, self.model)
        self.output = np.empty_like(proposed)
        self.writes = 0
        self.lib = platform()
        self.end = None
        if not self.lib.begin_release(*map(pack, limits()), PROFILES.index(mode) + 1):
            raise RuntimeError("release rejected")

    def on_release(self, t):
        super().on_release(t)
        if self.pair is not None and self.again:
            from thumb_relook_pair import compose, decide, inputs

            spec, method = self.pair
            x, thumb, finger, _ = inputs(
                self.skill, self.summary, self.first, self.choice
            )
            chosen = decide(spec, x)[method]
            self.composition = (x, thumb, finger, chosen, self.action)
            # Both decisions use the same causal observation. Neither writes
            # directly to the plant. The first possible change is still ahead.
            z = regrip(self.delay, UNIVERSAL)
            self.install(compose(z, self.start, thumb, finger, chosen), t)

    def __call__(self, t, m, d):
        try:
            super().__call__(t, m, d)
            if self.intercept is not None and self.again:
                self.intercept.tick(self, t, d)
        except Veto:
            if not self.lib.release_veto(t):
                raise RuntimeError("uncertain veto") from None
            raise
        enc = pack(self.encoder[t] * 1000)
        pressure = Touch.from_buffer_copy(np.rint(self.pad[t] * 1000).astype(np.int32))
        launch = t >= DECIDE and t == self.launch
        if launch:
            self.end = t + 1040
        target = integers(self.commands[t])
        out = self.lib.release_tick(t, enc, pressure, pack(target), launch)
        if out.seq != t + 1:
            raise RuntimeError(("rejected command", self.seed, t))
        received = np.frombuffer(out.command, dtype=np.int32)
        if not np.array_equal(received, target):
            raise RuntimeError("dispatch mismatch")
        self.output[t] = received / SCALE
        self.writes += 1

    def finished(self, t):
        return self.end == t


def execute(job, keep=False, *, velocity_change=0, signal=None):
    folder, case, mode = job
    seed, group, noise, sub, delay, eta = case
    if signal is not None and (mode != "cue_blind" or delay is not None or eta <= 89):
        raise ValueError("external timing requires a delegated hold and no future cue")
    if signal is None and delay is None:
        raise ValueError("missing timing source")
    # Use only the maximum authorized hold until an edge is delivered.
    # The controller is never given the callback or its future schedule.
    s = Port(folder, case if signal is None else (*case[:4], 550, eta), mode)
    sides = np.empty((N * sub, 2))
    finished = "launched"
    tr = None
    a = {}
    if velocity_change not in (-1, 0, 1) or (
        velocity_change and mode not in ("intercept", *PAIR)
    ):
        raise ValueError("velocity intervention outside the declared experiment")

    def external(t, m, d):
        nonlocal delay
        if signal is not None and delay is None and t >= PHOTO + 30:
            if signal(t):
                delay = s.delay = t - PHOTO
                s.reply = s.start = t
            elif t == PHOTO + 550:
                if not s.lib.release_veto(t):
                    raise RuntimeError("timeout veto rejected")
                raise Veto("missing_cue")
        # This change belongs to the test plant, after selecting the current
        # command. Neither the cue nor the controller sees the injected value.
        s(t, m, d)
        if velocity_change and t >= DECIDE and t == s.launch:
            d.qvel[23] += velocity_change / 1000

    try:
        r, tr = trial(
            ("refined", group, seed, sub, -1),
            True,
            targets=s.output,
            servo=external if velocity_change or signal is not None else s,
            sides=sides,
            finished=s.finished,
            prefix_ms=N - 1150,
        )
        assert s.end == len(tr["ctrl"]) == s.writes
        a = grade((*case[:4], delay, eta), s.hold, SHIFTS[s.choice], r, tr, s, sides)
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
            raise RuntimeError(("assessment mismatch", case, a["ok"], verdict))
    except Veto as v:
        finished = str(v)
        verdict = -1
    row = dict(
        seed=seed,
        group=group,
        noise=noise,
        sub=sub,
        policy=mode,
        delay=delay,
        eta=eta,
        status=finished,
        writes=s.writes,
        hold=s.hold,
        first=int(s.first is not None),
        reply=s.reply if delay is not None else None,
        regrip=int(s.again),
        stamp=18 if s.diagnostic else (s.stamp if s.asked else 0),
        used=int(s.used),
        action=s.action,
        launch=s.launch if tr is not None else "",
        risk=round(s.risk, 6) if s.risk is not None else "",
        **{
            k: a.get(k, "")
            for k in (
                "clamped",
                "again",
                "restored",
                "turn",
                "solo",
                "stable",
                "safe",
                "dist_mm",
                "degrees",
                "coast_deg",
                "depth_mm",
            )
        },
        ok=a.get("ok", 0),
        outcome={1: "success", 0: "failure", -1: "unknown"}[verdict],
    )
    if s.image is not None:
        for k, y in zip(("x", "y", "angle", "width"), s.image, strict=True):
            row["extra_" + k] = y
    else:
        for k in ("x", "y", "angle", "width"):
            row["extra_" + k] = ""
    if s.pair is not None:
        row["previous_action"] = row["action"]
        row.update(thumb="", index="", variant="")
        if s.composition is not None:
            _, thumb, finger, chosen, _ = s.composition
            row.update(thumb=thumb, index=finger, variant=chosen)
            row["action"] = (0, thumb, finger, f"{thumb}+{finger}")[chosen]
    return (row, tr, s) if keep else row


def batch(job):
    folder, case = job
    return [execute((folder, case, k)) for k in MODES]


def collect(folder, splits, n):
    with pool(n) as w:
        for k in splits:
            path = folder / f"{k}_rust.csv"
            data = jobs(k)
            if path.exists():
                with path.open() as f:
                    prev = list(csv.DictReader(f))
                assert len(prev) % len(MODES) == 0
                for i, r in enumerate(prev):
                    c = data[i // len(MODES)]
                    assert (int(r["seed"]), int(r["sub"]), r["policy"]) == (
                        c[0],
                        c[3],
                        MODES[i % len(MODES)],
                    )
                data = data[len(prev) // len(MODES) :]
            with path.open("a") as f:
                writer = None
                for i, rows in enumerate(w.map(batch, [(folder, c) for c in data])):
                    if writer is None:
                        writer = csv.DictWriter(
                            f, fieldnames=rows[0].keys(), lineterminator="\n"
                        )
                        if not f.tell():
                            writer.writeheader()
                    writer.writerows(rows)
                    f.flush()
                    if i % 50 == 0:
                        print(k, i, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("splits", nargs="+")
    p.add_argument("--jobs", type=int, default=5)
    a = p.parse_args()
    collect(a.folder, a.splits, a.jobs)
