"""Refine a fixed release with a population of timed interception and pinch commands."""

import argparse
import json
from copy import copy
from pathlib import Path

import hand
import mujoco as mj
import numpy as np
import spin
import thumb_spin as task
from mujoco.rollout import Rollout
from thumb_trials import conditions

SCALE = np.array(
    [
        14,
        14,
        12,
        13,
        25,
        10,
        0.065,
        0.09,
        0.036,
        0.032,
        0.23,
        0.08,
        18,
        20,
        0.07,
        0.09,
        0.03,
        0.045,
        0.037,
        0.03,
    ]
)
LOW = np.array(
    [
        260,
        250,
        22,
        24,
        312,
        35,
        0.55,
        0.84,
        -0.26,
        0.14,
        0.24,
        0,
        342,
        20,
        0.54,
        0.8,
        -0.19,
        0.08,
        -0.16,
        -0.18,
    ]
)
HIGH = np.array(
    [
        340,
        350,
        95,
        95,
        445,
        125,
        0.99,
        1.22,
        0.03,
        0.30,
        1.42,
        0.7,
        445,
        145,
        1.0,
        1.22,
        0.06,
        0.30,
        0.12,
        0.16,
    ]
)


def prepare(m, u, sub, group, seed):
    flow = conditions(seed, group)[0]
    model = copy(m)
    model.opt.timestep = 0.001 / sub
    d = mj.MjData(model)
    d.qpos[:] = task.initial()
    for wind, part in zip(flow, [u[:220], u[220:360]]):
        model.opt.wind[:] = wind
        for cmd in part:
            d.ctrl[:] = cmd
            mj.mj_step(model, d, nstep=sub)
    return model, np.r_[d.time, d.qpos, d.qvel], d.qacc_warmstart.copy(), sub


def cost(z, r):
    axis = hand.axis(z[:, :, 26:30])
    phase = np.unwrap(np.arctan2(-axis[:, :, 1], axis[:, :, 0]), axis=1)
    phase += np.where(phase[:, :1] < 0, 2 * np.pi, 0)
    pos = z[:, :, 23:26] * 1000
    distance = np.linalg.norm(pos[:, -1] - [71, 15, 134], axis=1)
    drift = np.linalg.norm(np.ptp(pos[:, -70:], axis=1), axis=1)
    turn = np.linalg.norm(np.ptp(axis[:, -70:], axis=1), axis=1)
    speed = np.max(abs(z[:, :, 30:52]) / spin.SPEED, (1, 2))
    error = abs(phase[:, -1] - 2 * np.pi)
    touch = (r[:, -70:, 1] > 0.005).mean(1)
    loss = (
        0.09 * distance
        + 3 * error
        + 2 * abs(axis[:, -1, 2])
        + 0.6 * np.log1p(drift)
        + 4 * turn
        + 2 * (1 - touch)
    )
    loss += 15 * np.maximum(speed - 0.98, 0) + 5 * np.maximum(
        -r[:, :, 0].min(1) * 1000 - 1.35, 0
    )
    passed = (
        (distance < 18)
        & (error < 0.23)
        & (drift < 2)
        & (turn < 0.085)
        & (touch > 0.95)
        & (speed <= 1)
    )
    return np.minimum(loss, 9) - passed * 2


def search(out, jobs, rounds):
    rng = np.random.default_rng(68491)
    m = task.plant()
    u = task.commands("selected")
    pool = Rollout(nthread=jobs)
    ds = [mj.MjData(m) for _ in range(jobs)]
    still = [prepare(m, u, s, "still", 0) for s in [1, 2, 4]]
    gusts = [prepare(m, u, 1, "light", k) for k in range(38510, 38538)]
    old = np.array([task.parameters(k)[1] for k in ("selected", "first")])
    for it in range(rounds):
        p = old[rng.integers(len(old), size=84)]
        spread = 10 ** rng.uniform(-2.5, -0.18, (len(p), 1))
        mutate = rng.random(p.shape) < rng.uniform(0.08, 0.76, (len(p), 1))
        candidates = np.vstack(
            [
                old,
                np.clip(
                    p + SCALE * spread * rng.normal(size=p.shape) * mutate, LOW, HIGH
                ),
            ]
        )
        cmd = task.catch(u[359], candidates, 340)
        losses = []
        for mo, x, warm, sub in [
            *still,
            *[gusts[j] for j in rng.choice(len(gusts), 5, replace=False)],
        ]:
            z, r = pool.rollout(
                mo, ds, x, cmd.repeat(sub, axis=1), initial_warmstart=warm
            )
            losses.append(cost(z[:, sub - 1 :: sub], r[:, sub - 1 :: sub]))
        loss = np.array(losses)
        score = (
            0.5 * loss[:3].max(axis=0) + loss[3:].mean(axis=0) + 0.2 * loss.mean(axis=0)
        )
        ids = np.unique(score.round(5), return_index=True)[1][:14]
        old = candidates[ids]
        print(it, round(score[ids[0]], 3), loss[:, ids[0]].round(2), flush=True)
        (out / f"round-{it:03}.json").write_text(
            json.dumps(
                [dict(zip(task.CATCH, c.tolist(), strict=True)) for c in old], indent=2
            )
            + "\n"
        )
    pool.close()


def evaluate(item):
    from thumb_trials import trial

    grip, group, seed, sub = item
    return trial(("selected", group, seed, sub, -1), grip=grip)["passed"]


def select(out, jobs):
    """Rank round winners with the full task criteria, on separate development winds."""
    from concurrent.futures import ProcessPoolExecutor

    winners = [json.loads(f.read_text())[0] for f in sorted(out.glob("round-*.json"))]
    grips = np.array([[p[k] for k in task.CATCH] for p in winners])
    with ProcessPoolExecutor(jobs) as pool:
        scores = np.array(
            list(
                pool.map(
                    evaluate, ((g, "still", 0, s) for g in grips for s in (1, 2, 4))
                )
            )
        ).reshape(-1, 3)
        ids = np.flatnonzero(scores.all(axis=1))
        if len(ids) == 0:
            raise RuntimeError("No round winner passed at all time steps")
        winds = np.array(
            list(
                pool.map(
                    evaluate,
                    (
                        (grips[i], "light", seed, 1)
                        for i in ids
                        for seed in range(48920, 48936)
                    ),
                )
            )
        ).reshape(-1, 16)
        best = ids[np.argmax(winds.sum(axis=1))]
    print(
        "Qualifying rounds",
        ids,
        "light wind scores",
        winds.sum(axis=1),
        "selected",
        best,
    )
    (out / "winner.json").write_text(json.dumps(winners[best], indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--jobs", type=int, default=16)
    p.add_argument("--rounds", type=int, default=40)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    search(args.out, args.jobs, args.rounds)
    select(args.out, args.jobs)
