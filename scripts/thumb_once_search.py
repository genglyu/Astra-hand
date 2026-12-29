"""Search in simulation for catches and a rule choosing one from a single RGB frame."""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
import argparse
import json
from copy import copy
from pathlib import Path
from xml.etree import ElementTree as ET

import hand
import mujoco as mj
import numpy as np
import spin
import thumb_spin as task
from mujoco.rollout import Rollout
from pen_lab import compact
from thumb_once import choose
from thumb_once_camera import observe
from thumb_search import HIGH, LOW, SCALE
from thumb_trials import reset

PREFIX = task.commands("refined")[:360]
BASE = task.parameters("refined")[1]
TIME = [0, 1, 4, 12]


def instrument():
    root = compact(hand.model(audit=True, as_xml=True))
    root.find("option").set("gravity", "0 0 -9.81")
    sensors = root.find("sensor")
    for child in list(sensors)[1:]:
        sensors.remove(child)
    for digit, body in [("thumb", "CMC"), ("index", "MCP"), ("middle", "MCP")]:
        ET.SubElement(
            sensors,
            "contact",
            name=digit,
            data="force",
            reduce="maxforce",
            num="1",
            geom1="barrel",
            subtree2=f"right_{digit}_{body}_VL",
        )
    m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    m.opt.density = 1.2
    m.opt.viscosity = 1.8e-5
    return m


def prepare(m, group, seed, sub=1):
    m = copy(m)
    d, flow = reset(m, group, seed, sub)
    for k, u in enumerate(PREFIX):
        if k == 350:
            frame = d.qpos.copy()
        m.opt.wind[:] = flow[int(k >= 220)]
        d.ctrl[:] = u
        mj.mj_step(m, d, nstep=sub)
    return m, np.r_[d.time, d.qpos, d.qvel], d.qacc_warmstart.copy(), sub, frame


def simulate(pool, ds, spec, cmd):
    m, x, w, sub, _ = spec
    z, r = pool.rollout(
        m, ds, x, cmd.repeat(sub, axis=1) if sub > 1 else cmd, initial_warmstart=w
    )
    axis = hand.axis(z[:, sub - 1 :: sub, 26:30])
    pos = z[:, sub - 1 :: sub, 23:26] * 1000
    phase = np.unwrap(np.arctan2(-axis[:, :, 1], axis[:, :, 0]), axis=1) + 2 * np.pi
    distance = np.linalg.norm(pos[:, -1] - [71, 15, 134], axis=1)
    drift = np.linalg.norm(np.ptp(pos[:, -85:], axis=1), axis=1)
    wobble = np.linalg.norm(np.ptp(axis[:, -85:], axis=1), axis=1)
    error = abs(phase[:, -1] - 2 * np.pi)
    speed = (np.abs(z[:, :, 30:52]) / spin.SPEED).max((1, 2))
    depth = -1000 * r[:, :, 0].min(axis=1)
    grip = r[:, -85 * sub :, 1::3]
    touch = ((grip[:, :, 0] > 0.005) & (grip[:, :, 1:].max(2) > 0.005)).mean(1)
    cost = (
        0.07 * distance
        + 2.5 * error
        + 1.5 * abs(axis[:, -1, 2])
        + 0.5 * np.log1p(drift)
        + 4 * wobble
        + 2 * (1 - touch)
    )
    cost += 15 * np.maximum(speed - 0.99, 0) + 4 * np.maximum(depth - 1.7, 0)
    ok = (
        (distance < 21)
        & (error < 0.26)
        & (drift < 2)
        & (wobble < 0.095)
        & (touch > 0.95)
        & (speed <= 1)
        & (depth < 2)
    )
    return ok.astype(float), np.minimum(cost, 10)


def shifted(delta):
    p = BASE.copy()
    p[TIME] += delta
    return p


def evolve(out, jobs, rounds):
    rng = np.random.default_rng(218721)
    m = instrument()
    pool = Rollout(nthread=jobs)
    ds = [mj.MjData(m) for _ in range(jobs)]
    cases = [
        prepare(m, g, k)
        for g in ("draft", "material", "angle")
        for k in range(112000, 112032)
    ]
    cases.extend(
        prepare(m, "light", k, s) for s in (2, 4) for k in range(112000, 112004)
    )
    old = np.array([shifted(x) for x in (0, 1, -1, 3, -3, 6, -6, 10, -10)])
    for it in range(rounds):
        p = old[rng.integers(len(old), size=72)]
        spread = 10 ** rng.uniform(-2, -0.28, (len(p), 1))
        mutate = rng.random(p.shape) < rng.uniform(0.08, 0.78, (len(p), 1))
        candidates = np.vstack(
            [
                old,
                np.clip(
                    p + SCALE * spread * rng.normal(size=p.shape) * mutate, LOW, HIGH
                ),
            ]
        )
        cmd = task.catch(PREFIX[-1], candidates, 395)
        pick = rng.choice(len(cases), 16, replace=False)
        hit, loss = np.array(
            [simulate(pool, ds, cases[i], cmd) for i in pick]
        ).transpose(1, 0, 2)
        value = hit - 0.04 * loss
        ranks = value.mean(axis=0)
        chosen = [ranks.argmax()]
        # Keep complementary catches that rescue misses of the current population.
        for _ in range(8):
            gap = np.maximum(0, value - value[:, chosen].max(axis=1, keepdims=True))
            merit = gap.mean(0) + 0.045 * ranks
            merit[chosen] = -np.inf
            chosen.append(merit.argmax())
        for j in np.argsort(-ranks):
            if len(chosen) >= 16:
                break
            if j not in chosen:
                chosen.append(j)
        old = candidates[chosen]
        print(it, hit[:, chosen[0]].sum(), hit[:, chosen].max(1).sum(), flush=True)
        np.save(out / f"g{it:02}", old)
    pool.close()


def cases():
    for s in (1, 2, 4):
        yield "still", 0, s
        for group, n in [
            ("light", 12),
            ("draft", 64 if s == 1 else 24),
            ("material", 64 if s == 1 else 12),
            ("angle", 48 if s == 1 else 0),
        ]:
            for i in range(n):
                yield group, 124500 + i, s


def bank(out):
    timed = [shifted(x) for x in (0, -1, 1, -2, 2, -4, 4, -7, 7, -10, 10, 15, 20, 26)]
    grips = [*timed]
    for k in (5, 11, 17, 23, 29, 35):
        grips.extend(np.load(out / f"g{k:02}.npy")[:9])
    _, ix = np.unique(np.array(grips), axis=0, return_index=True)
    return np.asarray(grips)[np.sort(ix)], len(timed)


def matrix(out, jobs):
    m = instrument()
    actions, timed = bank(out)
    print(actions.shape, flush=True)
    cmd = task.catch(PREFIX[-1], actions, 595)
    info = list(cases())
    samples = []
    images = []
    with Rollout(nthread=jobs) as pool:
        ds = [mj.MjData(m) for _ in range(jobs)]
        for i, case in enumerate(info):
            spec = prepare(m, *case)
            images.append(spec[-1])
            samples.append(simulate(pool, ds, spec, cmd))
            if i % 20 == 0:
                print(i, np.array(samples)[:, 0, :].sum(0).max(), flush=True)
    obs = observe(images, [seed for g, seed, s in info])
    assert all(t is not None for t in obs)
    np.savez(
        out / "table.npz",
        actions=actions,
        timed=timed,
        obs=obs,
        hit=np.array(samples)[:, 0],
        loss=np.array(samples)[:, 1],
    )


def tree(x, targets, idx, depth, minimum=9):
    scores = targets[idx].sum(0)
    best = int(scores.argmax())
    if depth == 0 or len(idx) < 2 * minimum:
        return best
    merit = scores[best] + 1.4
    split = None
    for j in range(x.shape[1]):
        ids = idx[np.argsort(x[idx, j])]
        sums = targets[ids].cumsum(axis=0)
        total = sums.max(1) + (scores - sums).max(1)
        for k in range(minimum - 1, len(idx) - minimum):
            if total[k] > merit and x[ids[k], j] < x[ids[k + 1], j]:
                merit = total[k]
                split = (
                    j,
                    float(x[ids[k : k + 2], j].mean()),
                    ids[: k + 1],
                    ids[k + 1 :],
                )
    if split is None:
        return best
    j, t, l, r = split
    return {
        "axis": j,
        "threshold": t,
        "left": tree(x, targets, l, depth - 1),
        "right": tree(x, targets, r, depth - 1),
    }


def fit(out):
    tab = np.load(out / "table.npz")
    x, h, loss, p, n = [tab[k] for k in ("obs", "hit", "loss", "actions", "timed")]
    print("max", len(x), h.sum(0).max(), h.max(1).sum(), h[:, 0].sum())
    goals = h - 0.022 * loss
    ids = np.arange(len(x))
    rules = {
        "A": 0,
        "fixed": int(goals.sum(0).argmax()),
        "timing": tree(x, goals[:, :n], ids, 4),
        "C": tree(x, goals, ids, 4),
    }
    print(rules)
    for key, rule in rules.items():
        ix = [choose(rule, t) for t in x]
        print(key, h[ids, ix].sum(), np.unique(ix, return_counts=True))
    return p, rules


def write_policy(out, path):
    p, rules = fit(out)
    actions = []

    def remap(v):
        if isinstance(v, dict):
            return {**v, "left": remap(v["left"]), "right": remap(v["right"])}
        if v not in actions:
            actions.append(v)
        return actions.index(v)

    clean = {k: remap(rule) for k, rule in rules.items()}
    path.write_text(
        json.dumps({"actions": p[actions].tolist(), "rules": clean}, indent=2) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--jobs", type=int, default=16)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    evolve(args.out, args.jobs, 36)
    matrix(args.out, args.jobs)
    write_policy(args.out, args.out / "thumb_once.json")
