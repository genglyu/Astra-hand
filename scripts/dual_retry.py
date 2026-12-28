"""Keep controlling the two hands during an image outage at a static exchange.

One 200 ms retry budget, with two new exposures. No time reset or pose edit.
The optional scheduler can only pause at one of three stationary waypoints.
A persistent rejection keeps the last approved hold to the end of the run.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from dual_pass import Deferred
from dual_trial import NQ, SIDES, Amendment, physical, simulate
from magic_model import OUT
from roundtrip import SCHEDULE, perform
from roundtrip_plan import END
from roundtrip_trials import ATTACKS

REPORT = OUT / "dual_retry.json"
WAIT = 200
STOP_DELAY = 40


class Retry:
    def __init__(self):
        self.cut = None
        self.latched = False
        self.events = []

    def at(self, t):
        return t + (WAIT if self.cut is not None and t >= self.cut else 0)

    def run(self, m, d, path, fingers, stamps, gate):
        n = round(0.001 / m.opt.timestep)
        assert self.cut is None
        # Keep the controller's schedule clock separate from physical time.
        guard = {}
        commands = fingers.copy()

        def extend(a):
            i = self.cut if self.cut is not None else END
            return np.concatenate(
                (a[:, :i], a[:, i : i + 1].repeat(WAIT, axis=1), a[:, i:]), axis=1
            )

        def dispatch(q, t, now):
            nonlocal path
            try:
                new = gate(q, t, now)
            except Deferred as exc:
                if t not in ATTACKS or exc.step != ATTACKS[t][0]:
                    raise
                self.events.append(
                    {"gate": exc.step, "time_ms": now, "accepted": False}
                )
                # This second loss leaves both arm and finger references
                # unchanged, the plant and servos continue stepping.
                guard.clear()
                if self.cut is not None:
                    self.latched = True
                    return
                self.cut = t + STOP_DELAY
                cut = self.cut
                assert np.all(path[1:, cut] == 0)
                assert np.all(commands[cut * n : (cut + 10) * n] == commands[cut * n])
                # Repeat both images with real timestamps, never reuse a
                # successful first image from the rejected attempt.
                for stamp in sorted(stamps):
                    if stamp >= ATTACKS[t][1]:
                        guard[(stamp + WAIT) * n] = lambda q, s=stamp: dispatch(
                            q, s, s + WAIT
                        )
                hold = extend(path)
                hold[:, cut:] = path[:, cut : cut + 1]
                return Amendment(
                    STOP_DELAY * n,
                    commands[cut * n : cut * n + 1].repeat((END + WAIT - cut) * n, 0),
                    hold,
                )
            if new is None:
                return
            delay, revised = new[:2]
            if isinstance(new, Amendment):
                path = new.arm
            commands[t * n + delay :] = revised
            if self.cut is None:
                revised = np.vstack([revised, revised[-1:].repeat(WAIT * n, axis=0)])
            elif t == self.cut - STOP_DELAY:
                self.events.append(
                    {"gate": stamps[t][0], "time_ms": now, "accepted": True}
                )
            return Amendment(delay, revised, extend(path))

        for stamp in stamps:
            guard[stamp * n] = lambda q, s=stamp: dispatch(q, s, s)
        return simulate(
            m,
            d,
            extend(path),
            np.vstack([commands, commands[-1:].repeat(WAIT * n, axis=0)]),
            guard=guard,
        )


def run(job):
    t0, bad, mode = job
    state = Retry()
    previous = None

    def inject(side, now, frame):
        nonlocal previous
        if bad != side:
            return frame
        if now == ATTACKS[t0][1]:
            previous = frame.copy()
        if now == t0 or (mode.startswith("persistent") and now > t0):
            if mode.endswith("freeze"):
                return previous.copy()
            return np.zeros_like(frame)
        return frame

    m, r, o, images = perform(inspect=False, recovery=state, override=inject)
    checks = physical(m, r)
    assert state.cut == t0 + STOP_DELAY
    n = round(0.001 / m.opt.timestep)
    stop = END + WAIT if state.latched else state.cut + WAIT
    block = slice(state.cut * n, stop * n)
    assert np.all(r["ctrl"][block, :44] == r["ctrl"][state.cut * n, :44])
    positions = r["qpos"][block, NQ : NQ + 3] * 1000
    grip = r["loads"][:, :, 1:3].min(2)
    missed = int(np.sum(grip[120 * n :].max(1) <= 0.01))
    minimum = grip[block].min(0)
    times = sorted({int(k.split("_")[-1]) for k in images})
    result = {
        "time_ms": t0,
        "camera": bad,
        "input": mode,
        "events": state.events,
        "latched": state.latched,
        "elapsed_ms": len(r["ctrl"]) // n,
        "exposures_ms": times,
        "approved": o["approved"],
        "completed": o["passed"],
        "hold_ms": stop - state.cut,
        "support_gap_steps": missed,
        "min_right_left_pair_n": minimum.tolist(),
        "max_excursion_during_hold_mm": float(
            np.linalg.norm(positions - positions[0], axis=1).max()
        ),
        "peak_digit_n": float(r["loads"].max()),
        "other_digit_n": float(r["loads"][:, :, [0, 3, 4, 5]].max()),
        "overlap_ms": o.get("shared_ms"),
        "return_mm": o.get("return_error_mm"),
        **{
            k: checks[k]
            for k in (
                "actuator_checks",
                "other_contacts",
                "state_sha256",
                "control_sha256",
                "peak_overlap_mm",
            )
        },
    }
    print(
        job,
        "latched",
        state.latched,
        "finished",
        o["passed"],
        "drift",
        result["max_excursion_during_hold_mm"],
        "support",
        missed,
        flush=True,
    )
    return result


def design():
    for stamp in ATTACKS:
        for bad in SIDES:
            for mode in (
                "missing",
                "freeze",
                "persistent_missing",
                "persistent_freeze",
            ):
                yield stamp, bad, mode


def expected_times(t, latched):
    # Check the two repeated physical exposures and the shifted future gates.
    previous = ATTACKS[t][1]
    original = sorted(stamp for _, stamps, _ in SCHEDULE for stamp in stamps)
    result = [s for s in original if s <= t] + [previous + WAIT, t + WAIT]
    if not latched:
        result.extend(s + WAIT for s in original if s > t)
    return result


def summary(rows):
    for r, (t, bad, mode) in zip(rows, design(), strict=True):
        assert (r["time_ms"], r["camera"], r["input"]) == (t, bad, mode)
        assert r["actuator_checks"] and not r["other_contacts"]
        assert not r["support_gap_steps"] and not r["other_digit_n"]
        assert r["peak_digit_n"] < 3 and max(r["peak_overlap_mm"].values()) < 0.08
        assert r["elapsed_ms"] == END + WAIT and r["events"] == [
            {"gate": ATTACKS[t][0], "time_ms": t, "accepted": False},
            {"gate": ATTACKS[t][0], "time_ms": t + WAIT, "accepted": not r["latched"]},
        ]
        assert r["exposures_ms"] == expected_times(t, r["latched"])
        if mode.startswith("persistent"):
            assert r["latched"]
        if r["latched"]:
            assert not r["completed"] and ATTACKS[t][0] not in r["approved"]
            assert r["hold_ms"] == END + WAIT - t - STOP_DELAY
        else:
            assert r["hold_ms"] == WAIT
            if r["completed"]:
                assert r["approved"] == [label for label, _, _ in SCHEDULE]
                assert r["return_mm"] < 1.5 and min(r["overlap_ms"]) > 100.0
        assert r["max_excursion_during_hold_mm"] < 0.5
        assert r["min_right_left_pair_n"][1] > 0.03
        if t != 6160:
            assert min(r["min_right_left_pair_n"]) > 0.03
    return {
        group: {
            "n": len(z),
            "latched": sum(r["latched"] for r in z),
            "passed": sum(r["completed"] for r in z),
            "max_excursion_mm": max(r["max_excursion_during_hold_mm"] for r in z),
            "unsupported_steps": sum(r["support_gap_steps"] for r in z),
        }
        for group, z in (
            (group, [r for r in rows if r["input"].startswith("persistent") == flag])
            for group, flag in (("temporary", False), ("persistent", True))
        )
    }


def record(check=False, workers=4):
    if check:
        data = json.loads(REPORT.read_text())
        assert data["summary"] == summary(data["trials"])
    else:
        part = REPORT.with_suffix(".part.jsonl")
        rows = []
        with ProcessPoolExecutor(workers) as pool, part.open("w") as log:
            for row in pool.map(run, design(), buffersize=workers * 2):
                log.write(json.dumps(row, allow_nan=False) + "\n")
                log.flush()
                rows.append(row)
        data = {"origin": "simulation", "summary": summary(rows), "trials": rows}
        REPORT.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
        part.unlink()
    print(data["summary"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    record(**vars(p.parse_args()))
