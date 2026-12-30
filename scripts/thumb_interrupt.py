"""A change of timing within a live delegation, while both sides still carry load.

Only forward MuJoCo steps. The past commands are immutable. Retracing is an
explicitly allowed alternative under the same writer, never a post-revocation
write. Stop at a lost history, do not infer an outcome after the veto.
"""

import argparse
from pathlib import Path

import numpy as np
from thumb_defer_fit import sha
from thumb_defer_sim import HOLD, Held, bundle, data, held_target, save
from thumb_defer_source import DEST, ROOM, inputs
from thumb_pause import PHOTO
from thumb_relook_data import pool
from thumb_relook_grasp import H
from thumb_relook_rust import SCALE, integers, limits
from thumb_room_census import SUBSTEPS
from thumb_room_live import digest
from thumb_room_policy import decide, finish, frozen, parameters
from thumb_room_sim import EFFECTS, HANDOFF, STEPS

DUE = 20
LAGS = tuple(range(11))
SAMPLE = 8
ARRIVAL = ("pad_min", "min_n", "span_mm", "retained", "pad_now")
RESULTS = (
    "decline",  # a prior pad reading disallows accepting this change of plan
    "interrupted",  # lost the pad history after accepting
    "release",  # failed to hand off after the agreed release
    "support",  # no permission to strike
    "launched",
)


def retrace(delay, k):
    """First k release ticks, k returns to the last clamp target, then hold."""
    if type(k) is not int or k not in LAGS:
        raise ValueError("change outside the agreed time")
    old = held_target(delay, 0)
    new = held_target(delay, DUE)
    r = PHOTO + delay + H
    new[r : r + k] = old[r : r + k]
    new[r + k : r + 2 * k] = old[r - 1 : r + k - 1][::-1]
    assert np.array_equal(new[: r + k], old[: r + k])
    assert np.array_equal(new[r + DUE :], old[r:])
    assert (new[r + 2 * k - 1 : r + DUE] == old[r - 1]).all()
    q = integers(new[r - 1 : r + DUE + 1]).astype(np.int64)
    low, high, _, change = limits()
    if (q < low).any() or (q > high).any() or (abs(np.diff(q, axis=0)) > change).any():
        raise ValueError("reversal violates the existing command envelope")
    return new


def cohort(parent):
    work = inputs(parent, "test")
    groups = [{c[0] for c, _ in work if c[3] == sub} for sub in SUBSTEPS]
    keys = sorted(set.intersection(*groups))
    if len(keys) != 611:
        raise ValueError("expected the common 632 cohort")
    common = set(keys)
    result = [pair for pair in work if pair[0][0] in common]
    assert [(c[3], c[0]) for c, _ in result] == [
        (sub, key) for sub in SUBSTEPS for key in keys
    ]
    return result


def read_prefix(s, r, k):
    """A causal receipt for both command paths through the arrival tick."""
    return digest(np.c_[s.pad[r - 24 : r + k + 1], s.encoder[r - 24 : r + k + 1]])


class Return(Held):
    def target_at(self, delay, wait):
        if wait == 0:
            return held_target(delay, 0)
        if wait != DUE:
            raise ValueError("only the original or agreed deadline")
        return retrace(delay, self.lag)

    def compare(self, k, expected):
        self.lag = k
        opened = self.release(DUE)
        sub, r = self.sub, self.r
        obs = self.f.sensor
        np.testing.assert_array_equal(
            self.f.s[r * sub : (r + k) * sub], expected[: k * sub]
        )
        incoming = read_prefix(obs, r, k)
        pads = obs.pad[r - 24 : r + DUE + 1, 1:]
        failed = np.flatnonzero((pads <= 0.02).any(axis=1)) - 24
        first = int(failed[0]) if len(failed) else -1
        through = DUE if first < 0 else max(first, k)
        eligible = first < 0 or first > k
        assert eligible == bool(pads[: k + 25].min() > 0.02)
        arrival = np.r_[
            pads[: k + 25].min(),
            self.supported(r - 25, r + k),
            pads[k + 24].min(),
        ]
        loss = self.f.s[r * sub : (r + through) * sub, 62:64]
        broken = np.flatnonzero((loss <= 0.005).any(axis=1))
        load_loss = int(broken[0]) if len(broken) else -1
        # No acceptance judgment is based on the simulated load or object pose.
        assert int(self.hold[-1]) == (DUE if first < 0 else first)
        if first >= 0:
            assert not opened
        position = self.f.s[(r + through) * sub - 1]
        final = position[np.r_[22:29, 51:57]].copy()
        final_support = self.supported(r - 25, r + through)
        if eligible:
            np.testing.assert_array_equal(self.hold[1:4], final_support)
        stage = 0 if not eligible else 1 if first >= 0 else 2
        p = j = -1
        h = np.full(len(HANDOFF), np.nan)
        effects = np.full((len(STEPS), len(EFFECTS)), np.nan)
        effects[:, 0] = 0.0
        early = late = ""
        command = self.raw
        writes = r + through if first >= 0 else r + DUE + 40
        if opened:
            model = frozen(ROOM)
            p, _ = decide(model, "options", self.x)
            h = self.handoff(parameters(model, p, self.x))
            j = finish(model, p, self.x, self.late)
            early, late = digest(self.x), digest(self.late)
            command = self.options[j]
            stage = 3
            writes = self.launch
            if h[0]:
                effects = self.results(j)
                stage = 4
                writes = self.launch + 1040
        return {
            "arrival": arrival,
            "prefix": incoming,
            "stage": stage,
            "first_pad": first,
            "loss_step": load_loss,
            "through": through,
            "end_support": final_support,
            "end_state": final,
            "hold": self.hold,
            "hand": h,
            "picks": (p, j),
            "early": early,
            "late": late,
            "grid": effects,
            "writes": writes,
            "output": digest(integers(command[:writes]) / SCALE),
            "after": digest(command[r + DUE :]) if stage == 4 else "",
        }


def branch(item):
    c, first = item
    state = Return(c, first)
    state.release(0)
    r = state.r
    prefix = state.f.s[r * state.sub : (r + max(LAGS)) * state.sub].copy()
    sensing = [read_prefix(state.f.sensor, r, k) for k in LAGS]
    z = bundle([state.compare(k, prefix) for k in LAGS])
    np.testing.assert_array_equal(z["prefix"], sensing)
    return z | {"seed": c[0], "sub": c[3], "history": int(state.history)}


def check(b, work, d):
    np.testing.assert_array_equal(
        np.c_[b["seed"], b["sub"]], [(c[0], c[3]) for c, _ in work]
    )
    index = {
        (s, a): i for i, (s, a) in enumerate(zip(d["seed"], d["sub"], strict=True))
    }
    j = [index[c[0], c[3]] for c, _ in work]
    np.testing.assert_array_equal(d["history"][j], b["history"])
    np.testing.assert_array_equal(d["hold"][j, -1], b["hold"][:, 0])
    for name in ("grid", "hand", "picks"):
        np.testing.assert_array_equal(d[name][j, -1, 0], b[name][:, 0])
    gap = b["first_pad"]
    status = b["stage"]
    np.testing.assert_array_equal(status == 0, (gap >= 0) & (gap <= np.array(LAGS)))
    np.testing.assert_array_equal(status == 1, gap > np.array(LAGS))
    np.testing.assert_array_equal(status > 0, b["arrival"][..., 0] > 0.02)
    np.testing.assert_array_equal(status >= 2, b["hold"][..., 0] > 0.02)
    np.testing.assert_array_equal(status >= 3, b["hold"][..., 4] == 1)
    issued = status == 4
    np.testing.assert_array_equal(issued, b["hand"][..., 0] == 1)
    g = b["grid"]
    np.testing.assert_array_equal(
        np.isfinite(g[..., 1]), np.broadcast_to(issued[..., None], g.shape[:-1])
    )
    okay = (
        issued
        & (b["end_support"][..., 2] == 1)
        & (b["history"][:, None] == 1)
        & (b["hand"][..., 1] == 1)
    )
    np.testing.assert_array_equal(
        g[..., 0] == 1, okay[..., None] & (g[..., 1:5] == 1).all(-1)
    )
    assert ((status >= 0) & (status < len(RESULTS))).all()
    assert not (np.diff(b["arrival"][..., 0], axis=1) > 0).any()
    assert not (np.diff(b["arrival"][..., 3], axis=1) > 0).any()
    assert not (b["writes"] > 2000).any()


def collect(folder, parent, jobs):
    work = cohort(parent)
    d = data(parent / "test.npz")
    parts = folder / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    chunks = []
    with pool(jobs) as w:
        for start in range(0, len(work), 18):
            group = work[start : start + 18]
            path = parts / f"interrupt_{start:04d}.npz"
            if not path.exists():
                part = bundle(list(w.map(branch, group)))
                check(part, group, d)
                save(path, **part)
            part = data(path)
            check(part, group, d)
            chunks.append(part)
            print("interrupt", start + len(group), len(work), flush=True)
    batch = {k: np.concatenate([old[k] for old in chunks]) for k in chunks[0]}
    check(batch, work, d)
    save(
        folder / "interrupt.npz",
        **batch,
        lags=LAGS,
        stages=RESULTS,
        arrival_fields=ARRIVAL,
        handoff=HANDOFF,
        hold_fields=HOLD,
        steps=STEPS,
        effects=EFFECTS,
        due=DUE,
        source=sha(parent / "test.npz"),
        policy=sha(ROOM / "policy.json"),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--parent", type=Path, default=DEST)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    collect(args.folder, args.parent, args.jobs)
