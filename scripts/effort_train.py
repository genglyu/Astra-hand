"""Search all five fingers symmetrically for efficient, robust in-hand controllers."""

import argparse
import json
import time
from copy import copy
from itertools import combinations
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from demo import profile
from effort import NAMES, WEIGHTS, terms
from fruit import (
    FINGER_DOF,
    PERIOD,
    base,
    commands,
    high,
    init,
    initial_pose,
    low,
    play,
    pre,
    scales,
    specimen,
)
from hand import ROOT, URDF
from mujoco.rollout import Rollout

GROUPS = tuple(FINGER_DOF.values())
HOLD = 860
START = len(pre)
COLUMNS = (
    "turns",
    "up",
    "excursion_mm",
    "drift_mm",
    "wobble_deg",
    "depth_mm",
    "peak_n",
    "speed",
    "min_stroke_deg",
    "contact",
    "settled",
    "pass",
    "task",
    *NAMES,
)


def parameter(kind):
    p = np.asarray(profile(kind)["coefficients"])
    return np.vstack([base, base, p])


def controls(p):
    return {"grip": p[0], "offset": p[1] - p[0], "coefficients": p[2:]}


def describe(kind, p):
    return {
        "cycles": profile(kind)["cycles"],
        **{k: v.tolist() for k, v in controls(p).items()},
    }


def parked(p, block, pose, throughout=False):
    item = p.copy()
    if throughout:
        item[0, block] = pose
    item[1, block] = pose
    item[2:, block] = 0.0
    return item


def options(seed):
    # All fingers get exactly the same set of options (up to their actual joint dimensions).
    grip, neutral, sin, cos = seed
    candidates = [(init, True), (init, False), (grip, False)]
    for a in np.arange(1, 8) * np.pi / 4:
        pose = np.clip(
            neutral + (sin * np.sin(a) + cos * (1.0 - np.cos(a))) * scales, low, high
        )
        candidates.extend([(pose, False), (pose, True)])
    return candidates


def starts(seed):
    choices = options(seed)
    result = [seed]
    for block in GROUPS:
        result.extend(
            parked(seed, block, rest[block], constant) for rest, constant in choices
        )
    for a, b in combinations(GROUPS, 2):
        for op1, op2 in (
            (0, 0),
            (0, 1),
            (1, 0),
            (1, 1),
            (2, 2),
            (5, 6),
            (6, 5),
            (8, 7),
            (7, 8),
        ):
            left, f = choices[op1]
            right, g = choices[op2]
            result.append(parked(parked(seed, a, left[a], f), b, right[b], g))
    return np.array(result)


def refine_starts(centre, seed, rng):
    """Revisit every digit and every joint, including rest poses outside the initial stroke."""
    poses = [centre]
    for block in GROUPS:
        # Span the full allowed box. A finger can block adjacent fingers even
        # if it never touches the object. Include both directions of lateral splay.
        for pose in (low, high, init, seed[0], centre[0], centre[1]):
            poses.append(parked(centre, block, pose[block], True))
        for _ in range(36):
            pose = (
                rng.uniform(low, high)
                if rng.random() < 0.5
                else init + rng.uniform(-1, 1, 22) * scales
            )
            poses.append(parked(centre, block, np.clip(pose, low, high)[block], True))
        live = centre.copy()
        live[:, block] = seed[:, block]
        poses.append(live)
        for j in range(block.start, block.stop):
            for scale in (0.0, 0.4, 0.8):
                v = centre.copy()
                v[2:, j] *= scale
                poses.append(v)
    return np.unique(poses, axis=0)


class Lab:
    def __init__(self, kind, jobs):
        self.kind = kind
        self.cycles = profile(kind)["cycles"]
        self.m = specimen(kind, "effort")
        self.ds = [mj.MjData(self.m) for _ in range(jobs)]
        self.pool = Rollout(nthread=jobs)
        self.chunk = jobs * 2
        self.seed = parameter(kind)
        m = self.m
        assert m.nsensordata == 7 + 22 and (m.actuator_gear[:, 0] == 1).all()
        assert np.array_equal(m.actuator_trnid[:, 0], np.arange(22))
        limits = {
            j.get("name"): float(j.find("limit").get("velocity"))
            for j in ET.parse(URDF).findall("joint")
            if j.get("type") == "revolute"
        }
        self.speed = np.array([limits[m.joint(j).name] for j in range(m.nu)])
        self.baseline = self.batch(self.seed[None], self.cases(1, 0))[0, 0, -4:]
        assert np.all(self.baseline > 0)

    def cases(self, count, seed):
        # Retain the nominal scene, draw independent perturbed scenes for all other rows.
        rng = np.random.default_rng(seed)
        models = [self.m]
        d = initial_pose(self.m)
        x = np.tile(np.r_[0.0, d.qpos, d.qvel], (count, 1))
        for i in range(1, count):
            m = copy(self.m)
            ratio = rng.uniform(0.95, 1.05)
            m.body("item").mass[:] *= ratio
            m.body("item").inertia[:] *= ratio
            m.geom("skin").friction[0] = rng.uniform(0.74, 0.82)
            mj.mj_setConst(m, mj.MjData(m))
            models.append(m)
            for _ in range(128):
                delta = rng.uniform(-0.001, 0.001, 3)
                d = initial_pose(m, delta)
                mj.mj_fwdPosition(m, d)
                if not any(c.dist < 0 for c in d.contact):
                    break
            else:
                raise ValueError("Invalid reset")
            x[i, 1:30] = d.qpos
        return x, models

    def batch(self, p, tests):
        x, models = tests
        u = np.stack(
            [commands(self.kind, cycles=self.cycles, **controls(v)) for v in p]
        )
        jobs, scenes = np.indices((len(p), len(x))).reshape(2, -1)
        output = []
        for i in range(0, len(jobs), self.chunk):
            b = scenes[i : i + self.chunk]
            action = u[jobs[i : i + self.chunk]]
            s, r = self.pool.rollout([models[j] for j in b], self.ds, x[b], action)
            output.append(self.metrics(s, r, x[b], action))
        return np.concatenate(output).reshape(len(p), len(x), -1)

    def metrics(self, s, r, x, u):
        # qpos(0) = x[:,1:30], s starts after the first integration step.
        active = s[:, START - 1 :, 23:30]
        xyz = active[:, :, :3]
        a, b, c, d = np.moveaxis(active[:, :, 3:], 2, 0)
        theta = np.unwrap(
            np.arctan2(2 * (c * d + a * b), 1.0 - 2 * (b * b + d * d)), axis=1
        )
        turns = (theta[:, -1] - theta[:, 0]) / (2.0 * np.pi)
        up = (2 * (a * c + b * d)).min(1)
        stroke = np.min(np.diff(theta[:, :-HOLD:PERIOD], axis=1), 1) * 180 / np.pi
        excursion = np.linalg.norm(xyz - xyz[:, :1], axis=-1).max(1) * 1000
        drift = np.linalg.norm(np.ptp(xyz[:, -500:], axis=1), axis=1) * 1000
        wobble = np.ptp(theta[:, -500:], axis=1) * 180 / np.pi
        depth = -1000 * r[:, :, 0].min(1)
        peak = r[:, START:, 1].max(1)
        speed = (np.abs(s[:, :, 30:52]).max(1) / self.speed).max(1)
        # Maximum per-contact normal is a conservative training surrogate for total load.
        touched = r[:, :, 4] > 0.01
        touch = touched[:, START:-HOLD].mean(1)
        held = touched[:, -500:].mean(1)
        error = np.abs(turns - 2)
        ok = (
            (error < 0.06)
            & (up > np.cos(np.pi / 6))
            & (stroke > 0)
            & (excursion < 25)
            & (drift < 1)
            & (wobble < 2)
            & (depth < 1)
            & (speed <= 1)
            & (touch > 0.96)
            & (held > 0.98)
        )
        risk = (
            0.5 * error
            + 0.012 * np.maximum(peak - 19, 0)
            + 0.4 * np.maximum(depth - 0.86, 0)
            + 0.35 * np.maximum(0.94 - up, 0)
            + 0.04 * np.maximum(drift - 0.6, 0)
            + 0.02 * np.maximum(wobble - 1.25, 0)
            + 0.07 * np.maximum(speed - 0.94, 0)
            + 0.4 * np.maximum(error - 0.035, 0)
        )
        task = (~ok) * 1.0 + np.minimum(risk, 1.0)
        delta = np.diff(s[:, :, 1:23], axis=1, prepend=x[:, None, 1:23])
        costs = terms(delta, r[:, :, 7:], u)
        result = np.column_stack(
            [
                turns,
                up,
                excursion,
                drift,
                wobble,
                depth,
                peak,
                speed,
                stroke,
                touch,
                held,
                ok,
                task,
                costs,
            ]
        )
        result[~np.isfinite(result).all(1)] = 0.0
        result[result[:, 1] == 0, 12] = 3.0
        return result

    def score(self, stats, penalty):
        failure = stats[:, :, 12]
        effort = (stats[:, :, -4:] / self.baseline) @ WEIGHTS
        # Require nominal success; bad rollouts cannot buy back task failure by doing nothing.
        cost = np.where(stats[:, :, 11] > 0, effort, 1.0)
        return (
            failure.mean(1)
            + 0.65 * failure[:, 0]
            + penalty * (0.7 * cost.mean(1) + 0.3 * cost[:, 0])
        )


def signature(p):
    return tuple(bool(np.any(p[2:, sl])) for sl in GROUPS)


def mutate(parents, seed, n, rng, early):
    bank = options(seed)
    pop = []
    for i in range(n):
        z = parents[i % len(parents)].copy()
        block = GROUPS[rng.integers(5)]
        r = rng.random()
        width = rng.choice(
            [0.025, 0.055, 0.1, 0.19] if early else [0.006, 0.014, 0.03, 0.065]
        )
        if r < 0.12:
            # Both suppression and reactivation are possible at every iteration.
            if rng.random() < 0.15:
                z[:, block] = seed[:, block]
            else:
                pose, f = bank[rng.integers(len(bank))]
                z = parked(z, block, pose[block], f)
        elif r < 0.32:
            # Structured shrinkage, including individual joint elimination.
            if rng.random() < 0.72:
                active = np.where(np.any(z[2:] != 0, axis=0))[0]
                if len(active):
                    block = rng.choice(active)
            z[2:, block] *= rng.choice([0.0, 0.45, 0.70, 0.85, 0.95])
        elif r < 0.48:
            w = rng.normal(size=22) * scales * width
            if not early and rng.random() < 0.55:
                w *= 0.40
            z[1, block] += w[block]
            if rng.random() < 0.5:
                z[0, block] += w[block]
        else:
            active = z[2:] != 0
            if rng.random() < 0.04:
                active[:] = True
            z[2:] += rng.normal(size=(2, 22)) * width * active
            if rng.random() < 0.40:
                z[2:] *= rng.uniform(0.90 if early else 0.96, 1.0, size=(1, 22))
            if rng.random() < 0.30:
                w = rng.normal(size=22) * scales * width * 0.32
                z[:2] += w
        z[:2] = np.clip(z[:2], low, high)
        pop.append(z)
    return np.concatenate((parents, np.array(pop)))


def select(lab, p, mat, penalty, early):
    cost = lab.score(mat, penalty)
    first = cost.argsort()
    if not early:
        return p[first[:6]], first[0]
    # A separate beam keeps temporarily inaccurate alternatives alive during exploration.
    smooth = np.mean(np.minimum(mat[:, :, 12] - (1.0 - mat[:, :, 11]), 0.75), axis=1)
    smooth += np.mean(np.minimum(abs(mat[:, :, 0] - 2.0), 0.6), axis=1) + np.maximum(
        mat[:, 0, 5] - 0.95, 0
    )
    smooth += penalty * np.minimum(mat[:, 0, -4:] / lab.baseline, 2.0) @ WEIGHTS
    best = first[:3].tolist()
    seen = {signature(z) for z in p[best]}
    for i in smooth.argsort():
        sig = signature(p[i])
        if sig not in seen:
            best.append(i)
            seen.add(sig)
        if len(best) == 6:
            break
    for i in first:
        if len(best) >= 6:
            break
        if i not in best:
            best.append(i)
    return p[best], first[0]


def run(lab, opt):
    out = opt.out
    out.mkdir(exist_ok=True, parents=True)
    t = time.monotonic()
    rng = np.random.default_rng(opt.seed)
    p = starts(lab.seed)
    if opt.polish:
        with np.load(opt.polish / (lab.kind + "_selection.npz")) as src:
            centre = src["p"][int(src["chosen"])]
        blocks = refine_starts(centre, lab.seed, rng)
        screening = lab.batch(blocks, lab.cases(1, opt.seed))
        order = lab.score(screening, opt.penalty).argsort()
        # Always retain the previous incumbent. Keep a second, diverse set
        # for combinations which need to be retuned after a block change.
        keep = [centre, *blocks[order[:18]]]
        seen = set()
        for i in order:
            sig = signature(blocks[i])
            if sig not in seen:
                seen.add(sig)
                keep.append(blocks[i])
        p = np.unique(keep, axis=0)
    top = p[:1]
    history = []
    path = out / (lab.kind + ".json")
    print("Baseline", lab.kind, lab.baseline, flush=True)
    for step in range(opt.rounds + 1):
        early = step <= max(3, opt.rounds // 3)
        if step:
            p = mutate(top, lab.seed, opt.population, rng, early)
        scenes = (7 if early else 10) if opt.polish else (4 if early else 6)
        mat = lab.batch(p, lab.cases(scenes, opt.seed + step))
        top, i = select(lab, p, mat, opt.penalty, early)
        cost = lab.score(mat, opt.penalty)[i]
        history.append(top[0])
        print(
            step,
            round(time.monotonic() - t, 1),
            round(cost, 4),
            int(mat[i, :, 11].sum()),
            len(mat[i]),
            "groups",
            "".join(str(int(v)) for v in signature(top[0])),
            "turn/work/travel",
            mat[i, 0, [0, 14, 13]].round(3),
            flush=True,
        )
        np.save(out / (lab.kind + "_history.npy"), history)
    candidates = [np.array(history), top, lab.seed[None]]
    if opt.polish:
        candidates.append(centre[None])
    p = np.unique(np.concatenate(candidates), axis=0)
    stats = lab.batch(p, lab.cases(opt.validation, opt.seed + 4000))
    score = lab.score(stats, opt.penalty)
    valid = stats[:, 0, 11] == 1
    hit = stats[:, :, 11].sum(axis=1)
    # Enforce a success-rate floor relative to the best available validation score.
    best = hit[valid].max()
    eligible = valid & (hit >= best - int(0.025 * opt.validation))
    order = np.lexsort((score, ~eligible))
    for idx in order:
        r, _ = play(lab.kind, **controls(p[idx]))
        if r["passed"]:
            break
    else:
        raise RuntimeError("No feasible profile")
    cfg = describe(lab.kind, p[idx])
    path.write_text(json.dumps(cfg, indent=2) + "\n")
    log = {
        "seed": opt.seed,
        "rounds": opt.rounds,
        "population": opt.population,
        "penalty": opt.penalty,
        "weights": dict(zip(NAMES, WEIGHTS.tolist())),
        "normalization": lab.baseline.tolist(),
        "validation_seed": opt.seed + 4000,
        "n": opt.validation,
        "selected": int(idx),
        "hits": int(hit[idx]),
        "best": int(best),
        "warm_start": lab.kind + ("_selection.npz" if opt.polish else ".json"),
        "history": [list(signature(row)) for row in history],
        "columns": COLUMNS,
        "validation": stats[idx].tolist(),
    }
    (out / (lab.kind + "_train.json")).write_text(json.dumps(log, indent=1) + "\n")
    np.savez_compressed(
        out / (lab.kind + "_selection.npz"),
        p=p,
        score=score,
        hits=hit,
        stats=stats,
        chosen=idx,
    )
    print(
        "Final",
        path,
        log["hits"],
        r["turns"],
        signature(p[idx]),
        "work",
        stats[idx, 0, 14],
        flush=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=("apple", "ball"))
    ap.add_argument("--penalty", type=float, default=0.7)
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--rounds", type=int, default=42)
    ap.add_argument("--population", type=int, default=32)
    ap.add_argument("--validation", type=int, default=64)
    ap.add_argument("--seed", type=int, default=2116)
    ap.add_argument(
        "--polish",
        type=Path,
        help="Directory from an earlier search. Reopen every finger and refine.",
    )
    ap.add_argument("--out", type=Path, default=ROOT / ".cache" / "effort")
    opt = ap.parse_args()
    if (
        not np.isfinite(opt.penalty)
        or opt.penalty < 0
        or min(opt.jobs, opt.rounds, opt.population) < 1
        or opt.validation < 2
    ):
        ap.error(
            "Expected a nonnegative penalty, positive counts, and at least 2 validation scenes"
        )
    lab = Lab(opt.kind, opt.jobs)
    try:
        run(lab, opt)
    finally:
        lab.pool.close()
