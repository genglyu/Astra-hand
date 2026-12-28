"""Refine a periodic open-loop motion under randomized mass, grip location and friction."""

import argparse
import json
import time
from copy import copy

import mujoco as mj
import numpy as np
from fruit import PERIOD, START, commands, init, pre, profile, scales, specimen
from hand import ROOT, axis
from mujoco.rollout import Rollout
from scipy.spatial.transform import Rotation


class Trials:
    def __init__(self, kind, threads, yaw=False, simple=False, five=False):
        self.kind = kind
        self.five = profile("apple_five") if five else None
        self.simple = profile(kind + "_simple") if simple else None
        self.yaw = yaw
        self.key = kind + ("_yaw" if yaw else "") + ("_simple" if simple else "")
        if five:
            self.key += "_five"
        self.m = specimen(kind, instrument="fingers" if five else True)
        self.ds = [mj.MjData(self.m) for _ in range(threads)]
        self.pool = Rollout(nthread=threads)
        d = mj.MjData(self.m)
        d.qpos[:22] = init
        d.qpos[22:25] = START
        self.x0 = np.r_[0.0, d.qpos, d.qvel]
        self.seed = np.array(
            (self.simple or self.five or profile(kind))["coefficients"]
        ).reshape(-1)
        self.mask = np.ones((2, 22))
        if simple:
            self.mask[:, 5:9] = 0
            self.mask[:, 13 : 17 if kind == "ball" else 13] = 0
            if kind == "apple":
                self.mask[:, :5] = 0
        self.mask = self.mask.ravel()
        if self.five:
            self.seed = np.r_[self.five["grip"], self.seed]
            self.mask = np.r_[scales * 0.40, self.mask]

    def cases(self, n, seed):
        rng = np.random.default_rng(seed)
        x = np.tile(self.x0, (n, 1))
        domain = [self.m]
        for i in range(1, n):
            m = copy(self.m)
            ratio = rng.uniform(0.95, 1.05)
            m.body("item").mass[:] *= ratio
            m.body("item").inertia[:] *= ratio
            m.geom("skin").friction[0] = rng.uniform(0.74, 0.82)
            mj.mj_setConst(m, mj.MjData(m))
            x[i, 23:26] += rng.uniform(-0.001, 0.001, 3)
            domain.append(m)
        if self.yaw:
            start = Rotation.from_quat(x[:, 26:30], scalar_first=True)
            angles = rng.uniform(-np.pi, np.pi, n)
            angles[: max(2, n // 5)] = 0.0
            rotated = Rotation.from_euler("x", angles[:, None]) * start
            x[angles != 0, 26:30] = rotated.as_quat(scalar_first=True)[angles != 0]
        return x, domain

    def score(self, p, tests):
        x, models = tests
        if self.five:
            u = np.stack(
                [commands(self.kind, coefficients=v[22:], grip=v[:22]) for v in p]
            )
        else:
            u = np.stack(
                [commands(self.kind, coefficients=v, simple=self.simple) for v in p]
            )
        job, domain = np.indices((len(p), len(x))).reshape(2, -1)
        results = []
        for i in range(0, len(job), 36):
            ci = domain[i : i + 36]
            s, r = self.pool.rollout(
                [models[j] for j in ci], self.ds, x[ci], u[job[i : i + 36]]
            )
            active = s[:, len(pre) - 1 :: 5]
            q = active[:, :, 26:30]
            w, a, b, c = np.moveaxis(q, 2, 0)
            theta = np.unwrap(
                np.arctan2(2 * (b * c + w * a), 1 - 2 * (a * a + c * c)), axis=1
            )
            turn = (theta[:, -1] - theta[:, 0]) / (2 * np.pi)
            upright = axis(q)[:, :, 0].min(1)
            drift = (
                np.linalg.norm(np.ptp(active[:, -100:, 23:26], axis=1), axis=1) * 1000
            )
            wobble = np.ptp(theta[:, -100:], axis=1) * 180 / np.pi
            force = r[:, len(pre) :, 1].max(1)
            depth = -1000 * r[:, :, 0].min(1)
            # Require repeated load on each digit when optimizing the five-finger motion.
            if self.five:
                each = r[:, len(pre) : -860, 7::3].reshape(len(s), -1, PERIOD, 5)
                duration = (each > 0.1).sum(2)
                missed = (duration <= 10).mean(1).max(1)
            else:
                missed = np.zeros(len(s))
            results.append(
                np.column_stack([turn, upright, drift, wobble, force, depth, missed])
            )
        mat = np.concatenate(results).reshape(len(p), len(x), 7)
        turn, up, drift, wobble, force, depth, missed = np.moveaxis(mat, 2, 0)
        error = abs(turn - 2)
        loss = (
            error + 0.28 * np.maximum(error - 0.04, 0) + 0.5 * np.maximum(0.93 - up, 0)
        )
        loss += (
            0.15 * np.maximum(depth - 0.9, 0)
            + 0.006 * np.maximum(force - 16, 0)
            + 0.009 * np.maximum(force - 23, 0)
        )
        loss += 0.025 * np.maximum(drift - 0.6, 0) + 0.01 * np.maximum(wobble - 1.0, 0)
        ok = (error < 0.055) & (up > 0.87) & (drift < 1) & (wobble < 2) & (depth < 1)
        loss += 0.45 * missed
        ok &= missed == 0
        cost = (
            np.minimum(0.4, loss).mean(1)
            + 0.12 * (1 - ok.mean(1))
            + 0.5 * loss[:, 0]
            + 0.1 * (1 - ok[:, 0])
        )
        if self.yaw:
            cost = (
                np.mean(np.minimum(loss, 0.34), 1)
                + 0.115 * (1 - ok.mean(1))
                + 0.24 * loss[:, 0]
                + 0.12 * (1 - ok[:, 0])
            )
        return cost, ok.sum(1), mat


def optimize(lab, opt):
    rng = np.random.default_rng(opt.seed)
    top = lab.seed[None]
    folder = ROOT / ".cache" / "refine"
    folder.mkdir(exist_ok=True, parents=True)
    t = time.monotonic()
    history = []
    for i in range(opt.rounds):
        # Preserve several independent parents and evaluate all against identical perturbations.
        samples = top[rng.integers(len(top), size=opt.population)]
        spread = rng.choice([0.008, 0.018, 0.035, 0.065], size=(len(samples), 1))
        p = np.vstack(
            [top, samples + spread * rng.normal(size=samples.shape) * lab.mask]
        )
        cost, hit, mat = lab.score(
            p, lab.cases(9 if opt.yaw else 6, opt.seed + 101 + i)
        )
        idx = cost.argsort()[:5]
        top = p[idx]
        history.extend(top[:2])
        print(
            i,
            round(time.monotonic() - t, 1),
            round(float(cost.min()), 4),
            hit[idx],
            mat[idx[0], :, 0].round(3),
            flush=True,
        )
        np.save(folder / f"{lab.key}_history.npy", np.array(history))
    shortlist = np.unique(np.vstack([lab.seed, history]), axis=0)
    score, hits, mat = lab.score(
        shortlist, lab.cases(64 if opt.yaw else 40, opt.seed + 3000)
    )
    idx = score.argmin()
    print("Selection", idx, "passes", hits[idx], "nominal", mat[idx, 0], flush=True)
    path = folder / (lab.key + ".json")
    extra = {"grip": shortlist[idx, :22].tolist()} if lab.five else {}
    path.write_text(
        json.dumps(
            {
                **(lab.simple or {}),
                **extra,
                "cycles": profile(lab.kind)["cycles"],
                "coefficients": shortlist[idx, -44:].reshape(2, -1).tolist(),
            },
            indent=2,
        )
        + "\n"
    )
    np.savez(
        folder / (lab.key + "_selection.npz"),
        p=shortlist,
        cost=score,
        hits=hits,
        stats=mat,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=("ball", "apple"))
    p.add_argument("--seed", type=int, default=137)
    p.add_argument("--rounds", type=int, default=22)
    p.add_argument("--population", type=int, default=24)
    p.add_argument("--jobs", type=int, default=10)
    p.add_argument("--yaw", action="store_true")
    p.add_argument("--simple", action="store_true")
    p.add_argument("--five", action="store_true")
    opt = p.parse_args()
    if opt.five and (opt.kind != "apple" or opt.simple):
        p.error("Use --five with apple only")
    lab = Trials(opt.kind, opt.jobs, opt.yaw, opt.simple, opt.five)
    try:
        optimize(lab, opt)
    finally:
        lab.pool.close()
