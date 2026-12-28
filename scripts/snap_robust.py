"""Train the recovery and hold over multiple initial placements. Fixed commands, no privileged feedback."""

import argparse
from time import monotonic

import numpy as np
from mujoco.rollout import Rollout
from snap import CACHE, mj
from snap_hide import world
from snap_play import CONTROL, from_search
from snap_polish import adjust, source
from snap_search import PRE
from snap_visibility import camera
from spin import HIGH, LOW, SPEED, axis


class Bench:
    def __init__(self, seed, jobs):
        self.z = z = dict(np.load(CACHE / f"polish{seed}.npz"))
        self.a = from_search(seed)
        opt, ref = source(int(z["parent"]), int(z["row"]))
        self.cut = (PRE + int(z["at"])) // 2
        base = ref[self.cut :]
        self.pool = Rollout(nthread=jobs)
        self.m, _q, _v, _R, _c = world(opt)
        self.ds = [mj.MjData(self.m) for _ in range(jobs)]
        self.factor = round(0.002 / opt.dt)
        self.chunk = 2 * jobs
        self.raw = adjust(z["p"], base, z["knots"])
        self.prefix = ref[: self.cut]

    def close(self):
        self.pool.close()

    def starts(self, n, seed):
        offset = np.random.default_rng(seed).uniform(-0.2, 0.2, (n, 2))
        offset[0] = 0.0
        a = self.a
        p = np.tile(np.r_[0.0, a["q"], np.zeros(34)], (n, 1))
        for j in [23, 30]:
            p[:, j : j + 3] += offset @ a["R"][:, :2].T * 0.001
        s, _r = self.pool.rollout(
            self.m, self.ds, p, self.prefix.repeat(self.factor, axis=0)
        )
        return s[:, -1].copy()

    def eval(self, x, u, length=1210):
        i, j = np.indices([len(u), len(x)]).reshape(2, -1)
        records = []
        for start in range(0, len(i), self.chunk):
            ii = i[start : start + self.chunk]
            jj = j[start : start + self.chunk]
            cmd = u[ii]
            cmd = np.concatenate([cmd, cmd[:, -1:].repeat(length // 2, axis=1)], axis=1)
            s, r = self.pool.rollout(
                self.m, self.ds, x[jj], cmd.repeat(self.factor, axis=1)
            )
            records.append(self.score(s, r))
        return np.vstack(records).reshape(len(u), len(x), -1)

    def score(self, s, r):
        eye = self.a["eye"]
        k = self.factor
        t = -min(250 * k, s.shape[1] // 2)
        p = s[:, t::k, 23:26]
        q = s[:, t::k, 30:33]
        grip = r[:, t:, 1:19:3]
        good = (grip > 0.01).mean(1)[:, [0, 2, 3, 4]].min(1)
        force = grip.mean(1).max(1)
        drift = (
            np.maximum(
                np.linalg.norm(np.ptp(p, axis=1), axis=1),
                np.linalg.norm(np.ptp(q, axis=1), axis=1),
            )
            * 1000
        )
        a = axis(s[:, t::k, 26:30])
        b = axis(s[:, t::k, 33:37])
        rear = (1000 * ((q - p) * b).sum(2)).min(1)
        tilt = (b @ self.a["R"][:, 2]).min(1)

        def side(d, n):
            return np.einsum("ijk,ijk->ij", d, n) / np.linalg.norm(d, axis=2)

        edge = np.abs(side(eye - p, a)).max(1)
        facing = side(eye - q, b).min(1)
        angle = np.abs(
            side(
                eye - s[:, 50 * k : 135 * k : k, 23:26],
                axis(s[:, 50 * k : 135 * k : k, 26:30]),
            )
        ).max(1)
        speed = (np.max(abs(s[:, :, 37:59]), axis=1) / SPEED).max(1)
        depth = -r[:, :, 0].min(1) * 1e3
        between = -r[:, :, -1].min(1) * 1000
        success = (
            (drift < 1.46)
            & (rear > 10.0)
            & (good > 0.94)
            & (facing > 0.78)
            & (tilt > 0.64)
            & (depth < 0.62)
            & (between < 0.46)
            & (speed < 0.99)
        )
        visible = success & (edge < 0.08) & (facing > 0.84)
        loss = (
            1.4 * (~success)
            + 0.45 * (~visible)
            + 0.88 * (1 - good)
            + 0.46 * np.minimum(np.log1p(drift), 3.0)
        )
        loss += (
            0.26 * np.log1p((edge / 0.045) ** 2)
            + 0.22 * np.log1p((angle / 0.21) ** 2)
            + 0.25 * np.maximum(0.9 - facing, 0)
        )
        loss += np.minimum(
            1.0, np.maximum(0.0, 18.0 - rear) * 0.075
        ) + 0.038 * np.maximum(0.0, force - 5.0)
        loss += (
            2.0 * np.maximum(depth - 0.47, 0.0)
            + 3.0 * np.maximum(speed - 0.91, 0.0)
            + 3.0 * np.maximum(between - 0.27, 0.0)
        )
        return np.column_stack(
            [
                loss,
                success,
                visible,
                good,
                drift,
                rear,
                edge,
                facing,
                angle,
                force,
                speed,
                depth,
                between,
            ]
        )


def rank(s):
    return 0.73 * s[:, :, 0].mean(1) + 0.27 * s[:, 0, 0]


def train(opts):
    t = monotonic()
    rng = np.random.default_rng(opts.seed + 123)
    lab = Bench(opts.parent, opts.jobs)
    dest = CACHE / f"robust{opts.parent}.npz"
    try:
        x = lab.starts(14, opts.seed)
        take = np.unique(np.r_[0:14, np.linspace(15, len(lab.raw) - 1, 20).astype(int)])
        pool = lab.raw[take]
        s = lab.eval(x, pool, 1220)
        order = rank(s).argsort()
        print(
            "initial",
            round(monotonic() - t, 1),
            "nominal",
            s[0, 0].round(3),
            "before",
            s[0].mean(0).round(3),
            "after",
            s[order[0]].mean(0).round(3),
            take[order[:4]],
            flush=True,
        )
        parents = pool[order[:4]]
        hall = [parents[0]]
        np.savez_compressed(
            CACHE / f"prescreen{opts.parent}.npz", items=pool, stats=s, take=take
        )
        for z in range(opts.rounds):
            pool = list(parents)
            while len(pool) < opts.pop:
                u = parents[len(pool) % 4].copy()
                joints = rng.choice(
                    np.arange(13), size=rng.choice([1, 2, 4, 9, 13]), replace=False
                )
                scale = rng.choice([0.018, 0.038, 0.055, 0.10])
                amp = rng.normal(size=len(joints)) * scale
                at = rng.choice([4, 24, 53, 76, 94, 108, 132])
                w = np.clip((np.arange(len(u)) - at) / 19.0, 0.0, 1.0)
                if rng.random() < 0.33:
                    w = w * (
                        1.0 - np.clip((np.arange(len(u)) - at - 20) / 21.0, 0.0, 1.0)
                    )
                u[:, joints] += w[:, None] * amp
                pool.append(np.clip(u, LOW, HIGH))
            pool = np.array(pool)
            s = lab.eval(lab.starts(8, opts.seed + z + 130), pool, 880)
            order = rank(s).argsort()
            parents = pool[order[:4]].copy()
            hall.append(parents[0])
            print(
                "epoch",
                z,
                round(monotonic() - t, 1),
                s[order[0], :, 1:9].mean(0).round(3),
                flush=True,
            )
        candidates = np.unique(np.stack([*parents, *hall, lab.raw[0]]), axis=0)
        s = lab.eval(lab.starts(40, opts.seed + 9988), candidates, 1220)
        order = rank(s).argsort()
        np.savez_compressed(
            dest, items=candidates[order], stats=s[order], prefix=lab.prefix
        )
        print(
            "final",
            round(monotonic() - t, 1),
            s[order[:4]].mean(1).round(3),
            flush=True,
        )
    finally:
        lab.close()


def install(parent, row, slopes):
    a = from_search(parent)
    reference = CONTROL.with_name("snap_before.npz")
    a["eye"] = camera(a["R"], a["c"], 0.2364, 0.5855)
    np.savez_compressed(reference, **a)
    with np.load(CACHE / f"robust{parent}.npz") as z:
        cmd = np.vstack([z["prefix"], z["items"][row]])
    a["cmd"] = np.vstack([cmd, np.tile(cmd[-1], (610, 1))])
    a["eye"] = camera(a["R"], a["c"], *slopes)
    np.savez_compressed(CONTROL.with_name("snap_stage.npz"), **a)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--jobs", type=int, default=15)
    a.add_argument("--seed", type=int, default=92648)
    a.add_argument("--parent", type=int, default=312)
    a.add_argument("--rounds", type=int, default=18)
    a.add_argument("--pop", type=int, default=22)
    a.add_argument("--install", type=int, metavar="ROW")
    a.add_argument("--slopes", nargs=2, type=float, default=(0.1775, 0.6686))
    opts = a.parse_args()
    if opts.install is None:
        train(opts)
    else:
        install(opts.parent, opts.install, opts.slopes)
