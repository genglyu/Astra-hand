"""Optimize one observation-independent 500 Hz Charge trajectory over full turns."""

import argparse
from pathlib import Path

import numpy as np
from hand import ROOT, axis
from learn import COLS, FWD, GATES, Lab, log

START = GATES[0]
STOP = 1550
KNOTS = 20
GAP = 46
STD = np.array([0.035, 0.014, 0.052] * 2)
BOUNDS = ([-0.16, -0.12, 0, -0.16, -0.11, 0], [0.8, 0.11, 1, 0.8, 0.135, 1])
PROFILE = ROOT / "controls" / "robust.npz"


class Search:
    def __init__(self, lab):
        self.lab = lab
        self.rng = np.random.default_rng(3371)
        self.env, self.states, _, _ = lab.start(512, 3751)
        tau = np.linspace(0, KNOTS, len(range(0, KNOTS * GAP, 2)))
        self.W = np.maximum(1 - np.abs(tau[:, None] - np.arange(1, KNOTS)), 0)
        self.ref = lab.ref[START + 1 : STOP + 1]
        self.a = axis(self.ref[:, 25:])
        theta = np.unwrap(np.arctan2(-self.a[:, 1], self.a @ FWD))
        self.turn = theta - theta[0]

    def controls(self, delta):
        base = self.lab.base[START:STOP]
        controls = np.tile(base, (len(delta), 1, 1))
        original = base[: KNOTS * GAP : 2, COLS]
        update = np.clip(original + self.W @ (delta * STD), *BOUNDS)
        controls[:, : KNOTS * GAP, COLS] = update.astype(np.float32).repeat(2, axis=1)
        return controls

    def metrics(self, s, forces):
        a = axis(s[:, :, 26:30])
        projected = a @ FWD
        radius = np.hypot(projected, a[:, :, 1]).min(1)
        phi = np.unwrap(np.arctan2(-a[:, :, 1], projected), axis=1)
        err = np.abs((phi - phi[:, :1]) - self.turn)
        tilt = np.linalg.norm(a - self.a, axis=-1)
        dist = np.linalg.norm(s[:, :, 23:26] - self.ref[:, 22:25], axis=-1)
        mismatch = tilt * 4 + dist * 90
        vel = np.max(
            abs(s[:, :, 30:52][:, :, COLS]) / np.array([16.0769, 16.0769, 11.6183] * 2),
            axis=(1, 2),
        )
        peak = forces.max((1, 2))
        ok = (vel < 0.98) & (radius > 0.092) & (err[:, -1] < 0.305)
        loss = 0.32 * (np.mean(np.minimum(mismatch, 2.0), axis=1) + mismatch[:, -1])
        loss += 0.14 * np.mean(np.minimum(err, 4), axis=1) + 0.75 * np.minimum(
            err[:, -1], 2.0
        )
        loss += (
            1.75 * np.maximum(0.21 - radius, 0) * 6.25 + np.maximum(vel - 0.94, 0) * 40
        )
        loss += 0.025 * np.maximum(peak - 27, 0) + 0.75 * (1.0 - ok)
        return np.stack(
            [np.minimum(loss, 10), ok, radius, err[:, -1], peak, vel], axis=1
        )

    def evaluate(self, delta, idx):
        controls = self.controls(delta)
        ii, jj = np.indices((len(idx), len(delta))).reshape(2, -1)
        out = []
        for off in range(0, len(ii), 96):
            i, j = idx[ii[off : off + 96]], jj[off : off + 96]
            s, f = self.lab.roll(self.states[i], controls[j], self.env[i])
            out.append(self.metrics(s, f))
        v = np.concatenate(out).reshape(len(idx), len(delta), -1).mean(0)
        v[:, 0] += 0.07 * np.mean(delta**2, axis=(1, 2))
        return v

    def run(self, gens=60, pop=28, trials=14):
        rng = self.rng
        shape = (KNOTS - 1, 6)
        zero = np.zeros(shape)
        elite = np.stack([zero] * 6)
        chosen = zero
        for g in range(gens):
            p = elite[rng.integers(0, len(elite), pop)].copy()
            p[:6] = elite
            p[6] = chosen
            p[7] = elite.mean(0)
            for i in range(8, pop):
                start = rng.integers(0, KNOTS - 1)
                width = rng.choice([2, 3, 5, 9, KNOTS - 1])
                start = min(start, KNOTS - 1 - width)
                if rng.uniform() < 0.2:
                    p[i, start : start + width] = elite[
                        rng.integers(len(elite)), start : start + width
                    ]
                else:
                    std = rng.uniform(0.12, 1.1) * (0.88 - 0.5 * g / gens)
                    p[i, start : start + width] += rng.normal(
                        scale=std, size=(width, 6)
                    )
            scores = self.evaluate(p, rng.choice(384, trials, replace=False))
            rank = np.argsort(scores[:, 0])
            elite = p[rank[:6]]
            if g % 4 == 3 or g == 0 or g == gens - 1:
                cand = np.stack([chosen, *elite[:3], elite.mean(0)])
                val = self.evaluate(cand, np.arange(384, 448))
                j = int(val[:, 0].argmin())
                chosen = cand[j].copy()
                log(
                    "iteration",
                    g,
                    "loss, proxy pass, radius, angle error, peak load, speed ratio",
                    np.round(val[j], 3),
                )
        perf = self.evaluate(np.stack([zero, chosen]), np.arange(448, 512))
        log("held-back search batch", np.round(perf, 3))
        return self.controls(chosen[None])[0][: KNOTS * GAP : 2, COLS].astype(
            np.float32
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--gens", type=int, default=60)
    parser.add_argument("--out", type=Path, default=PROFILE)
    opt = parser.parse_args()
    lab = Lab(opt.jobs)
    try:
        targets = Search(lab).run(opt.gens)
        np.savez_compressed(opt.out, start=START, targets=targets)
        log("Saved", opt.out, targets.shape)
    finally:
        lab.pool.close()


if __name__ == "__main__":
    main()
