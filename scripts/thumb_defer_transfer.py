"""Can practice restore a downstream choice when waiting is mandatory?

A separate diagnostic crosses the physical state at release with the phase
of the sensor noise sequence. Only that diagnostic borrows the command from
the branch which did not wait. It cannot be deployed or used as a feature.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from relook_policy import forest, infer
from thumb_defer_fit import LOCAL, sha
from thumb_defer_policy import CAMERA
from thumb_defer_sim import BATCH, Held, bundle, data, save, worklist
from thumb_defer_source import CLOCKS, ROOM
from thumb_relook_data import pool
from thumb_relook_rust import integers
from thumb_room_motion import SHIFTS, strike
from thumb_room_policy import decide, finish, frozen, parameters
from thumb_room_sim import EFFECTS, STEPS

PHASES = ((0, 0), (0, CAMERA), (CAMERA, 0), (CAMERA, CAMERA))
DELAY = CLOCKS.index(CAMERA)
SEED = 873277


def phased(source, r, wait, clock, first):
    """Match the sample clock after release. Leave the whole hold untouched."""
    if (wait, clock) not in PHASES or first not in (0, 1):
        raise ValueError("unknown phase")
    out = source.copy()
    i, j = r + wait + first, r + clock + first
    length = len(source) - max(i, j)
    if length < 1040 + 120 - first:
        raise ValueError("insufficient tail")
    out[i : i + length] = source[j : j + length]
    return out


def diagnostics(a, m):
    fixed = np.full((len(PHASES), len(STEPS), len(EFFECTS)), np.nan)
    fixed[..., 0] = 0.0
    outcomes = np.full((len(SHIFTS), len(STEPS), len(EFFECTS)), np.nan)
    outcomes[..., 0] = 0.0
    s = a.f.sensor
    error, jitter = s.error, s.jitter
    params = finger = command = None
    for k, (w, phase) in enumerate(PHASES):
        # At t, encoder error drives [t,t+1). The pad at t reports the
        # preceding physical interval, so its first shifted sample is t+1.
        s.error = phased(error, a.r, w, phase, 0)
        s.jitter = phased(jitter, a.r, w, phase, 1)
        if not a.release(w):
            continue
        if k == 0:
            p, _ = decide(m, "options", a.x)
            params = parameters(m, p, a.x)
        if params is None:
            continue
        a.handoff(params)
        if k == 0:
            finger = finish(m, p, a.x, a.late)
            command = integers(strike(a.target, finger)[a.r :])
        if not np.array_equal(command, integers(strike(a.target, finger)[a.r + w :])):
            raise ValueError("changed post-release reference")
        if a.transition[0]:
            fixed[k] = a.results(finger)
    s.error, s.jitter = error, jitter
    p = j = -1
    x = np.full(90, np.nan)
    late = np.full(179, np.nan)
    if a.release(CAMERA):
        x = a.x
        p, _ = decide(m, "options", x)
        a.handoff(parameters(m, p, x))
        late = a.late
        j = finish(m, p, x, late)
        if a.transition[0]:
            for f in range(len(SHIFTS)):
                outcomes[f] = a.results(f)
    return {
        "seed": a.case[0],
        "sub": a.sub,
        "reference": fixed,
        "available": int(command is not None),
        "grid": outcomes,
        "x": x,
        "late": late,
        "program": p,
        "finger": j,
    }


def branch(pair):
    return diagnostics(Held(*pair), frozen(ROOM))


def verify(b, d):
    for key in ("seed", "sub"):
        np.testing.assert_array_equal(b[key], d[key])
    np.testing.assert_array_equal(b["available"], d["hold"][:, 0, 4])
    np.testing.assert_array_equal(b["reference"][:, 0], d["grid"][:, 0, 0])
    np.testing.assert_array_equal(b["program"], d["picks"][:, DELAY, 0, 0])
    np.testing.assert_array_equal(b["finger"], d["picks"][:, DELAY, 0, 1])
    np.testing.assert_array_equal(b["x"], d["x"][:, DELAY])
    np.testing.assert_array_equal(b["late"], d["late"][:, DELAY, 0])
    np.testing.assert_array_equal(
        b["grid"][np.arange(len(b["seed"])), b["finger"]], d["grid"][:, DELAY, 0]
    )
    assert np.array_equal(
        (b["grid"][..., 0] == 1),
        (b["grid"][..., 1:5] == 1).all(-1)
        & (d["hand"][:, DELAY, 0, None, None, 1] == 1)
        & (d["history"][:, None, None] == 1)
        & (d["hold"][:, DELAY, None, None, 3] == 1),
    )


def collect(folder, stage, n, through=4):
    work = worklist(folder, stage, through)
    parts = folder / "parts"
    parts.mkdir(exist_ok=True, parents=True)
    chunks = []
    with pool(n) as w:
        for i in range(0, len(work), BATCH):
            part = work[i : i + BATCH]
            path = parts / f"transfer_{stage}_{i:05d}.npz"
            if path.exists():
                b = data(path)
            else:
                b = bundle(list(w.map(branch, part)))
                save(path, **b)
            np.testing.assert_array_equal(
                np.c_[b["seed"], b["sub"]], [(c[0], c[3]) for c, _ in part]
            )
            chunks.append(b)
            print("transfer", stage, i + len(part), len(work), flush=True)
    if through != 4:
        return
    result = {k: np.concatenate([b[k] for b in chunks]) for k in chunks[0]}
    save(
        folder / f"transfer_{stage}.npz",
        **result,
        phases=PHASES,
        shifts=SHIFTS,
        steps=STEPS,
        effects=EFFECTS,
    )


def load(folder, stage):
    b = data(folder / f"transfer_{stage}.npz")
    d = data(folder / f"{stage}.npz")
    v = data(folder / f"{stage}_view.npz")
    for key, values in (
        ("phases", PHASES),
        ("shifts", SHIFTS),
        ("steps", STEPS),
        ("effects", EFFECTS),
    ):
        np.testing.assert_array_equal(b[key], values)
    for key in ("seed", "sub"):
        np.testing.assert_array_equal(b[key], v[key])
    verify(b, d)
    return b, d, v


def features(x, program, late, view=None):
    if np.any((program < 0) | (program > 5)):
        raise ValueError("no feasible preparation")
    row = np.concatenate((x, np.eye(6)[program], late), axis=-1)
    if view is not None:
        row = np.concatenate((row, view, view - x[..., 69:73]), axis=-1)
    return row


def decide_finger(model, x, program, late, view=None):
    key = "visual" if view is not None else "proprio"
    return np.argmax(infer(model[key], features(x, program, late, view)), axis=-1)


def fit(b, v):
    g = b["grid"]
    ok = g[..., 0] == 1
    target = 0.75 * ok.all(-1) + 0.25 * ok[..., 0] - (g[..., 1] == 0).any(-1)
    m = {
        "delay": CAMERA,
        "seed": SEED,
        "config": LOCAL,
        "previous": sha(ROOM / "policy.json"),
    }
    for key in ("proprio", "visual"):
        good = b["program"] >= 0
        if key == "visual":
            good &= np.isfinite(v["extra"]).all(1)
        x = features(
            b["x"][good],
            b["program"][good],
            b["late"][good],
            v["extra"][good] if key == "visual" else None,
        )
        m[key] = forest(x, target[good], **LOCAL, seed=SEED)
    return m


def choices(m, b, v):
    good = b["program"] >= 0
    pick = b["finger"].astype(int).copy()
    pick[good] = decide_finger(m, b["x"][good], b["program"][good], b["late"][good])
    visual = pick.copy()
    good &= np.isfinite(v["extra"]).all(1)
    if good.any():
        visual[good] = decide_finger(
            m, b["x"][good], b["program"][good], b["late"][good], v["extra"][good]
        )
    return {"original": b["finger"], "practiced": pick, "camera": visual}


def train(folder):
    b, _, v = load(folder, "practice")
    check, _, vc = load(folder, "cal")
    assert not set(b["seed"]).intersection(check["seed"])
    assert len(b["seed"]) == 1066 and len(check["seed"]) == 696
    m = fit(b, v)
    choices(m, check, vc)
    path = folder / "transfer.json"
    raw = (json.dumps(m, separators=(",", ":"), allow_nan=False) + "\n").encode()
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError("different transfer weights")
    else:
        path.write_bytes(raw)
    print(path, len(raw), sha(path))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument(
        "stage", nargs="+", choices=("practice", "cal", "test", "train", "check")
    )
    p.add_argument("--jobs", type=int, default=5)
    p.add_argument("--through", type=int, choices=(1, 2, 4), default=4)
    a = p.parse_args()
    for stage in a.stage:
        if stage == "train":
            train(a.folder)
        elif stage == "check":
            for cohort in ("practice", "cal", "test"):
                b, _, _ = load(a.folder, cohort)
                print("checked", cohort, len(b["seed"]))
        else:
            collect(a.folder, stage, a.jobs, a.through)
