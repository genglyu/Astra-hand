"""Independent continuation experiments beginning while the index and middle still hold.

Never pass the physical tests, case, noise stream, integrator step, or future
readings to the decision functions. The reusable prefix ends before release.
"""

import argparse
from copy import copy
from pathlib import Path

import numpy as np
from thumb_defer_source import CLOCKS, LENSES, ROOM, inputs
from thumb_pause import PHOTO, RETURN
from thumb_pause_data import N
from thumb_relook_data import REPORT, local, pool, released
from thumb_relook_fast import Fork
from thumb_relook_grasp import H, regrip, supported
from thumb_relook_online import learned
from thumb_relook_pair import inputs as post_release
from thumb_relook_return import UNIVERSAL
from thumb_relook_rust import SCALE, integers
from thumb_room_motion import LENGTH
from thumb_room_policy import decide, finish, frozen, parameters
from thumb_room_sim import EFFECTS, HANDOFF, STEPS, Start, readout, trajectory_length

TIMES = (-20, *CLOCKS)
HOLD = ("pad_min", "min_n", "span_mm", "retained", "released", "travel", "stop_ms")
BATCH = 32


def schedule(delay, wait):
    """Insert copies of the last position target, without stopping the plant."""
    if wait not in CLOCKS:
        raise ValueError("unknown extension")
    return held_target(delay, wait)


def held_target(delay, wait):
    """The same motion, including intervening ticks for external cue checks."""
    if type(wait) is not int or not 0 <= wait <= max(CLOCKS):
        raise ValueError("invalid time")
    z = regrip(delay, UNIVERSAL)
    r = PHOTO + delay + H
    assert np.all(z[r - 18 : r] == z[r - 1])
    out = np.concatenate((z[:r], np.repeat(z[r - 1 : r], wait, axis=0), z[r:]))
    if len(out) != r + wait + RETURN + 1040 or len(out) > N:
        raise ValueError("outside the original time budget")
    return out


def signals(pad, encoder, trim, first, reply):
    """The arrays end at this tick. No trial key or model state."""
    if (
        len(pad) != len(encoder)
        or len(pad) - 1 - reply - H not in TIMES
        or len(first) != 5
        or first[4] not in (0, 1, 2)
    ):
        raise ValueError("invalid clock or incomplete record")
    p = pad[-20:].reshape(4, 5, 3)
    q = encoder[-20:, :13].reshape(4, 5, 13)
    initial = encoder[PHOTO - 9 : PHOTO + 1, :13].mean(0)
    prev = encoder[reply - 9 : reply + 1, :13].mean(0)
    now = q[-1].mean(0)
    x = np.r_[
        first,
        reply - PHOTO,
        trim[:13],
        pad[PHOTO : PHOTO + 10].mean(0),
        pad[reply - 9 : reply + 1].mean(0),
        p.mean(1).ravel(),
        p.min((0, 1)),
        p.max((0, 1)),
        prev - initial,
        now - prev,
        now - q[-2].mean(0),
        now - q[0].mean(0),
    ]
    if x.shape != (95,) or not np.isfinite(x).all():
        raise ValueError("invalid evidence")
    return x


def evidence(sensor, first, reply, tick):
    return signals(
        sensor.pad[: tick + 1], sensor.encoder[: tick + 1], sensor.trim, first, reply
    )


def support(center, sides):
    """True contact and centre excursion, independent of the pad estimate."""
    if len(center) != len(sides) + 1:
        raise ValueError("need both endpoints")
    floor = float(sides.min())
    span = float(np.linalg.norm(np.ptp(center, axis=0)) * 1000)
    return floor, span, int(floor > 0.005 and span < 1.0)


class Held(Start):
    target_at = staticmethod(schedule)

    def __init__(self, case, first):
        self.case, self.first = case, first
        self.sub = case[3]
        self.reply = PHOTO + case[4]
        r = self.r = self.reply + H
        end = r + max(CLOCKS)
        cmd = integers(schedule(case[4], max(CLOCKS))) / SCALE
        f = self.f = Fork(case, cmd, r)
        self.at_r = f.d
        self.prefix = f.pre
        # This is one common physical history up to r. The possible extra
        # observations exist only on the branch which stays clamped.
        f.run(copy(self.at_r), cmd, r, end)
        readout(f.s, f.sensor, self.sub, end)
        assert supported(f.sensor.pad, self.reply)
        self.observations = np.array(
            [evidence(f.sensor, first, self.reply, r + t) for t in TIMES]
        )
        self.history = bool(
            self.supported(PHOTO, self.reply)[2] and self.supported(r - 25, r)[2]
        )

    def supported(self, start, stop):
        i, j = start * self.sub, stop * self.sub
        return support(self.f.s[i - 1 : j, 22:25], self.f.s[i:j, 62:64])

    def release(self, wait):
        f, s = self.f, self.f.sensor
        a = self.r + wait
        self.raw = self.target_at(self.case[4], wait)
        self.launch = a + RETURN
        self.begin = self.launch - LENGTH
        cmd = integers(self.raw) / SCALE
        assert np.array_equal(cmd[: self.r], self.prefix)
        self.before = cmd[: self.begin]
        self.initial = copy(self.at_r)
        f.run(self.initial, cmd, self.r, self.begin)
        readout(f.s, s, self.sub, self.begin)
        p = s.pad[self.r - 24 : a + 1, 1:]
        bad = np.flatnonzero((p <= 0.02).any(axis=1))
        stop = int(bad[0]) - 24 if len(bad) else wait
        assert stop > 0 or not len(bad)
        floor, span, actual = self.supported(self.r - 25, self.r + stop)
        self.extended = actual
        opened = bool(not len(bad) and released(s.pad, a))
        end = self.r + stop if len(bad) else a + 40
        travel = trajectory_length(f.s[self.r * self.sub - 1 : end * self.sub])
        self.hold = [
            p[: stop + 25].min(),
            floor,
            span,
            actual,
            int(opened),
            travel,
            stop,
        ]
        if not opened:
            return False
        self.x = post_release(
            learned(REPORT)["return"], local(s, a), self.first[:4], int(self.first[4])
        )[0]
        return True

    def results(self, finger):
        grid = []
        for delta in STEPS:
            row, tr = self.run(finger, delta, keep=True)
            row["ok"] *= self.extended
            row["travel"] = trajectory_length(tr["q"][self.r * self.sub :])
            grid.append([row[k] for k in EFFECTS])
        return np.array(grid)


def branch(pair):
    case, first = pair
    a = Held(case, first)
    m = frozen(ROOM)
    shape = (len(CLOCKS), len(LENSES))
    x = np.full((len(CLOCKS), 90), np.nan)
    hand = np.full((*shape, len(HANDOFF)), np.nan)
    late = np.full((*shape, 179), np.nan)
    picks = np.full((*shape, 2), -1, dtype=np.int8)
    grid = np.full((*shape, len(STEPS), len(EFFECTS)), np.nan)
    grid[..., 0] = 0.0
    hold = []
    for k, w in enumerate(CLOCKS):
        usable = a.release(w)
        hold.append(a.hold)
        if not usable:
            continue
        x[k] = a.x
        for i, lens in enumerate(LENSES):
            p, _ = decide(m, lens, a.x)
            if i and picks[k, 0, 0] == p:
                for array in (picks, hand, late, grid):
                    array[k, i] = array[k, 0]
                continue
            hand[k, i] = a.handoff(parameters(m, p, a.x))
            late[k, i] = a.late
            j = finish(m, p, a.x, a.late)
            picks[k, i] = p, j
            if a.transition[0]:
                grid[k, i] = a.results(j)
    return {
        "seed": case[0],
        "sub": case[3],
        "history": int(a.history),
        "signal": a.observations,
        "hold": hold,
        "x": x,
        "hand": hand,
        "late": late,
        "picks": picks,
        "grid": grid,
    }


def bundle(items):
    return {key: np.asarray([a[key] for a in items]) for key in items[0]}


def save(path, **data):
    with path.with_suffix(".tmp").open("wb") as fp:
        np.savez_compressed(fp, **data)
    path.with_suffix(".tmp").replace(path)


def data(path):
    with np.load(path, allow_pickle=False) as arr:
        return dict(arr)


def verify(d, work):
    assert np.array_equal(np.c_[d["seed"], d["sub"]], [(c[0], c[3]) for c, _ in work])
    assert np.array_equal(
        d["signal"][:, :, :5],
        np.repeat(np.array([f for _, f in work])[:, None], len(TIMES), 1),
    )
    known = np.isfinite(d["grid"][..., 1])
    assert np.array_equal(
        known, np.repeat((d["hand"][..., 0] == 1)[..., None], len(STEPS), axis=-1)
    )
    assert np.array_equal(np.isfinite(d["x"]).all(axis=-1), d["hold"][..., 4] == 1)
    assert np.all(np.isin(d["grid"][..., 0], [0, 1]))
    assert np.all(d["grid"][..., 0] <= known)
    assert np.all(d["grid"][..., 0] <= d["hold"][:, :, None, None, 3])
    assert np.all(d["grid"][..., 0] <= d["history"][:, None, None, None])


def worklist(folder, stage, through):
    """Allow complete batches from a closed step while other steps are collected."""
    if through == 4:
        return inputs(folder, stage)
    if stage != "test" or through not in (1, 2):
        raise ValueError("partial batches apply only to the new cohort")
    records = inputs(folder, stage, (1,) if through == 1 else (1, 2))
    return records[: len(records) // BATCH * BATCH]


def collect(folder, stage, n, through=4):
    work = worklist(folder, stage, through)
    parts = folder / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    batches = []
    with pool(n) as workers:
        for i in range(0, len(work), BATCH):
            file = parts / f"{stage}_{i:05d}.npz"
            tasks = work[i : i + BATCH]
            if file.exists():
                part = data(file)
                verify(part, tasks)
            else:
                part = bundle(list(workers.map(branch, tasks)))
                verify(part, tasks)
                save(file, **part)
            batches.append(part)
            print(stage, i + len(tasks), len(work), flush=True)
    if through != 4:
        return
    d = {k: np.concatenate([b[k] for b in batches]) for k in batches[0]}
    verify(d, work)
    save(
        folder / f"{stage}.npz",
        **d,
        times=TIMES,
        clocks=CLOCKS,
        lenses=LENSES,
        steps=STEPS,
        effects=EFFECTS,
        handoff=HANDOFF,
        held=HOLD,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("stage", nargs="+", choices=("practice", "cal", "test"))
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--through", type=int, choices=(1, 2, 4), default=4)
    args = parser.parse_args()
    for stage in args.stage:
        collect(args.folder, stage, args.jobs, args.through)
