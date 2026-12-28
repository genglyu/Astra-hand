"""Generate counterfactual labels for the known 14 mm offset pen, then fit small policies."""

import argparse

import mujoco as mj
import numpy as np
from demo import charge, simulate
from edge import BINARY_N, COLS, GATES, NOISE_F, NOISE_Q, Controller, draw, hold, load
from hand import ROOT, axis, model
from learn import TRAIN_DOMAIN, Lab, domain_model, generate, log, regress
from marker_camera import CAM_LAGS, Camera, noisy
from mujoco.rollout import Rollout
from weighted import POLICIES, POLICY, VISUAL, readings, sample_mask

WORK = ROOT / ".cache" / "weight_learn"


class OffsetLab(Lab):
    def __init__(self, jobs):
        self.m = model(True, slug_mm=49)
        self.d = mj.MjData(self.m)
        self.base = hold(charge(self.m, self.d)[0])
        net = load()
        cmd = net["robust"].repeat(2, axis=0)
        self.base[GATES[0] : GATES[0] + len(cmd), COLS] = cmd
        self.shift = np.r_[-axis(self.d.qpos[25:]) * 0.014, 0.0, 0.0]
        nominal, data = simulate(
            "charge", self.m, controller=Controller(net, "tuned", 0), delta=self.shift
        )
        if not nominal["passed"]:
            raise ValueError("Reference placement must support the complete rotation")
        self.ref = data["qpos"]
        self.models = {env: domain_model(self.m, *env) for env in set(TRAIN_DOMAIN)}
        self.ds = [mj.MjData(self.m) for _ in range(jobs)]
        self.pool = Rollout(nthread=jobs)

    def placements(self, n, seed):
        return draw(n, seed) + self.shift

    def history(self, s, end):
        # Keep raw poses of prior exposures for the simulated optical front end.
        # They are never part of the policy input.
        poses = s[:, end - 1 - CAM_LAGS, 1:30]
        return np.concatenate((super().history(s, end), poses), axis=2)


def train():
    net = {"robust": load()["robust"]}
    rig = Camera(model(slug_mm=49))
    reps = 8
    for g in range(len(GATES)):
        with np.load(WORK / f"data{g}.npz") as src:
            records = dict(src)
        net[f"bank{g}"] = records["bank"]
        rng = np.random.default_rng(67203 + g)
        q = records["q"][:, :, :6]
        seen = rig.detect(records["q"][:, :, 6:])
        valid = seen[..., 2:] > 0.5
        baseline = np.nanmedian(np.where(valid, seen[..., :2], np.nan), axis=0)
        if not np.isfinite(baseline).all():
            raise ValueError("One or more markers were never visible")
        net[f"uv{g}"] = baseline.astype(np.float32)
        exp = noisy(np.repeat(seen, reps, axis=0), rng)
        enc = np.repeat(q, reps, axis=0)
        gain = np.tile([1, 1, 1, 1, 2, 2, 3, 4], len(q))[:, None, None]
        enc += rng.normal(scale=NOISE_Q, size=enc.shape) * gain
        f = np.repeat(records["f"], reps, axis=0)
        f *= rng.uniform(0.95, 1.05, size=(len(f), 1, 4))
        bits = (f + rng.normal(scale=NOISE_F, size=f.shape)) >= BINARY_N
        for mode in POLICIES[1:]:
            pix = (
                exp[:, sample_mask(GATES[g], VISUAL[mode])] if mode in VISUAL else None
            )
            x = readings(net, mode, g, enc, bits, pix)
            regress(net, g, mode, x, records["loss"], reps)
        log("Trained gate", g, "geometric visibility", round(float(valid.mean()), 4))
    POLICY.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(POLICY, **net)
    log("Saved", POLICY)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=10)
    p.add_argument("--reuse", action="store_true")
    p.add_argument("--episodes", type=int, default=2048)
    opt = p.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    if not opt.reuse:
        lab = OffsetLab(opt.jobs)
        try:
            generate(lab, n=opt.episodes, pop=120, work=WORK)
        finally:
            lab.pool.close()
        log("Saved simulated training episodes")
    train()
