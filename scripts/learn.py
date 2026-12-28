"""Offline simulation, motion library search and small residual policies for Charge."""

import argparse
import time
from copy import copy

import mujoco as mj
import numpy as np
from demo import CONE, charge, model, simulate
from edge import (
    BUNDLE,
    COLS,
    GATES,
    LAGS,
    MIXED,
    MODES,
    NOISE_F,
    NOISE_Q,
    draw,
    features,
    hold,
    initial,
    predict,
)
from hand import ROOT, axis
from mujoco.rollout import Rollout

WORK = ROOT / ".cache" / "learning"
DURATIONS = (188, 112, 112, 228)
ENDS = (*GATES[1:], 1540)
N_ACTIONS = 10
FWD = np.array([np.sin(CONE), 0, np.cos(CONE)])
TRAIN_DOMAIN = [(14, 0.70)] * 4 + [
    (mg, mu) for mg in (13, 14, 15) for mu in (0.65, 0.70, 0.75)
]
PROFILE = ROOT / "controls" / "robust.npz"
T0 = time.monotonic()


def log(*args):
    print(f"[{time.monotonic() - T0:6.1f}s]", *args, flush=True)


def domain_model(base, mass_g, friction):
    m = copy(base)
    p = m.body("pen")
    p.inertia[:] *= mass_g * 0.001 / p.mass[0]
    p.mass[:] = mass_g * 0.001
    m.geom("barrel").friction[0] = friction
    mj.mj_setConst(m, mj.MjData(m))
    return m


class Lab:
    def __init__(self, jobs=8, robust=False):
        self.m = model(True)
        self.d = mj.MjData(self.m)
        self.base = hold(charge(self.m, self.d)[0])
        if robust:
            with np.load(PROFILE) as src:
                targets = src["targets"].repeat(2, axis=0)
            self.base[GATES[0] : GATES[0] + len(targets), COLS] = targets
        self.ref = simulate("charge", self.m)[1]["qpos"]
        self.models = {env: domain_model(self.m, *env) for env in set(TRAIN_DOMAIN)}
        self.ds = [mj.MjData(self.m) for _ in range(jobs)]
        self.pool = Rollout(nthread=jobs)

    def roll(self, x, ctrl, domains):
        return self.pool.rollout(
            [self.models[TRAIN_DOMAIN[i]] for i in domains], self.ds, x, ctrl
        )

    def history(self, s, end):
        return s[:, end - 1 - LAGS, 1:23][:, :, COLS]

    def placements(self, n, seed):
        return draw(n, seed)

    def start(self, n, seed):
        x0 = initial(self.d, self.placements(n, seed))
        env = np.random.default_rng(seed + 1).integers(len(TRAIN_DOMAIN), size=n)
        s, f = self.roll(x0, self.base[: GATES[0]], env)
        return env, s[:, -1].copy(), self.history(s, len(s[0])), f[:, -1 - LAGS]

    def loss(self, s, gate):
        # Look ahead into final braking even for the first decision.
        # Pen measurements score alternative futures only during training.
        ref = self.ref[GATES[gate] + 1 : ENDS[-1] + 1]
        a = axis(s[:, :, 26:30])
        r = axis(ref[:, 25:])
        t = a @ FWD
        proj = np.hypot(t, a[:, :, 1])
        phi = np.unwrap(np.arctan2(-a[:, :, 1], t), axis=1)
        phi0 = np.unwrap(np.arctan2(-r[:, 1], r @ FWD))
        diff = phi - phi0
        diff -= 2 * np.pi * np.round(diff[:, :1] / (2 * np.pi))
        endpoint = abs(diff[:, -1])
        err = 28 * np.sum((a - r) ** 2, axis=-1) + np.sum(
            ((s[:, :, 23:26] - ref[:, 22:25]) * 125) ** 2, axis=-1
        )
        track = np.mean(np.log1p(err), axis=1)
        speed = np.max(
            abs(s[:, :, 30:52][:, :, COLS]) / np.array([16.0769, 16.0769, 11.6183] * 2),
            axis=(1, 2),
        )
        radius = proj.min(1)
        good = (endpoint < 0.34) & (speed < 0.985) & (radius > 0.088)
        loss = 0.23 * track + 0.34 * np.minimum(endpoint, 2.0)
        loss += np.maximum(0.17 - radius, 0) * 7 + np.maximum(speed - 0.97, 0) * 30
        return loss + 1.45 * (1.0 - good)

    def score(self, states, env, bank, gate, collect=False):
        n, a = len(states), len(bank)
        controls = np.tile(self.base[GATES[gate] : ENDS[-1]], (a, 1, 1))
        controls[:, : 2 * bank.shape[1], COLS] = bank.repeat(2, axis=1)
        ii, jj = np.indices((n, a)).reshape(2, -1)
        costs, qs, fs, xs = [], [], [], []
        end = ENDS[gate] - GATES[gate]
        for k in range(0, len(ii), 96):
            i, j = ii[k : k + 96], jj[k : k + 96]
            s, f = self.roll(states[i], controls[j], env[i])
            costs.append(self.loss(s, gate))
            if collect:
                xs.append(s[:, end - 1].copy())
                qs.append(self.history(s, end))
                fs.append(f[:, end - 1 - LAGS])
        loss = np.concatenate(costs).reshape(n, a)
        if not collect:
            return loss
        return loss, *(
            np.concatenate(rows).reshape(n, a, *rows[0].shape[1:])
            for rows in (xs, qs, fs)
        )


def candidates(lab, gate, n, seed):
    rng = np.random.default_rng(seed)
    t, dur = GATES[gate], DURATIONS[gate]
    base = lab.base[t : t + dur : 2, COLS]
    k = round(dur / 46)
    grid = np.linspace(0, k, len(base))
    interp = np.maximum(1 - np.abs(grid[:, None] - np.arange(1, k)), 0)
    std = np.array([0.044, 0.018, 0.066] * 2)
    noise = rng.normal(size=(n, k - 1, 6)) * std * rng.uniform(0.12, 1.2, (n, 1, 1))
    controls = base + interp @ noise
    lo = np.array([-0.16, -0.12, 0, -0.16, -0.11, 0])
    hi = np.array([0.80, 0.11, 1, 0.80, 0.135, 1])
    controls = np.clip(controls, lo, hi)
    controls[0] = base
    return controls.astype(np.float32)


def generate(lab, n=1280, pop=112, work=WORK):
    env, x, q, f = lab.start(n, 4111)
    rng = np.random.default_rng(5111)
    for gate in range(len(GATES)):
        actions = candidates(lab, gate, pop, 700 + gate)
        # Sample a diverse set of reachable states. Search a small common
        # library greedily by how much each extra action improves coverage.
        subset = rng.choice(n, size=48, replace=False)
        losses = lab.score(x[subset], env[subset], actions, gate)
        cost = np.log(0.12 + losses)
        keep = [0]
        best = cost[:, 0]
        for _ in range(N_ACTIONS - 1):
            gain = np.maximum(best[:, None] - cost, 0).mean(0)
            gain[keep] = -np.inf
            j = int(gain.argmax())
            keep.append(j)
            best = np.minimum(best, cost[:, j])
        bank = actions[keep]
        log("Phase", gate, "library", keep)
        loss, xs, qs, fs = lab.score(x, env, bank, gate, True)
        quality = np.log(0.18 + loss)
        tuned = 0
        top = quality.argmin(1)
        log(
            "median losses fixed/best candidate",
            np.round(
                np.median(np.stack([loss[:, tuned], loss.min(1)]), axis=1),
                3,
            ),
            "wins",
            np.bincount(top, minlength=N_ACTIONS),
        )
        np.savez_compressed(
            work / f"data{gate}.npz",
            q=q,
            f=f,
            x=x,
            env=env,
            loss=loss,
            bank=bank,
            tuned=tuned,
        )
        # Include states from the phase-wise constant policy, the offline
        # optimizer, and a stochastic mixture of other promising continuations.
        idx = np.arange(n)
        pick = np.where(idx < n // 3, tuned, top)
        exploratory = (quality + 0.60 * rng.normal(size=loss.shape)).argmin(1)
        pick[idx >= n * 2 // 3] = exploratory[idx >= n * 2 // 3]
        x, q, f = xs[idx, pick], qs[idx, pick], fs[idx, pick]


def fit(net, gate, data, mode, *, mixed=False):
    # Multiple independent, noisy readouts of the same underlying trajectory.
    rng = np.random.default_rng(7421 + gate)
    qa = np.repeat(data["q"], 6, axis=0)
    fa = np.repeat(data["f"], 6, axis=0)
    noise = rng.normal(scale=NOISE_Q, size=qa.shape)
    if mixed:
        noise *= np.tile([1.0, 1.0, 2.0, 3.0, 4.0, 5.0], len(data["q"]))[:, None, None]
    qa += noise
    fa *= rng.uniform(0.95, 1.05, size=(len(fa), 1, 4))
    fa += rng.normal(scale=NOISE_F, size=fa.shape)
    x = features(qa, fa, mode)
    regress(net, gate, mode, x, data["loss"], 6)


def regress(net, gate, mode, x, loss, repeats):
    from sklearn.neural_network import MLPRegressor

    test = x[:32]
    mu = x.mean(0)
    scale = 1.0 / np.maximum(x.std(0), 0.0005)
    x = np.clip((x - mu) * scale, -5, 5).astype(np.float32)
    y = -np.log(0.18 + loss)
    y = np.clip(y - y.mean(1, keepdims=True), -3, 3)
    y = np.repeat(y, repeats, axis=0).astype(np.float32)
    mlp = MLPRegressor(
        hidden_layer_sizes=(32, 16),
        batch_size=128,
        random_state=87 + gate,
        learning_rate_init=0.003,
        alpha=0.04,
        tol=1e-4,
        max_iter=220,
        n_iter_no_change=12,
    )
    mlp.fit(x, y)
    prefix = f"{mode}{gate}_"
    for key, value in [
        ("mu", mu),
        ("scale", scale),
        *[(f"w{i}", v) for i, v in enumerate(mlp.coefs_)],
        *[(f"b{i}", v) for i, v in enumerate(mlp.intercepts_)],
    ]:
        net[prefix + key] = value.astype(np.float32)
    np.testing.assert_allclose(
        predict(net, mode, gate, test), mlp.predict(x[:32]), atol=1e-4
    )


def train(path, mixed=False):
    with np.load(PROFILE) as src:
        net = {"robust": src["targets"]}
    tuned = []
    for gate in range(len(GATES)):
        with np.load(WORK / f"data{gate}.npz") as raw:
            data = dict(raw)
        net[f"bank{gate}"] = data["bank"]
        i = GATES[gate] - GATES[0]
        expected = net["robust"][i // 2 : (i + DURATIONS[gate]) // 2]
        np.testing.assert_array_equal(data["bank"][0], expected)
        tuned.append(int(data["tuned"]))
        for mode in ("joint",) if mixed else MODES:
            fit(net, gate, data, mode, mixed=mixed)
        log("Trained phase", gate)
    net["tuned"] = np.array(tuned, dtype=np.int32)
    path.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(path, **net)
    log("Saved", path)


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument(
        "--reuse",
        action="store_true",
        help="Fit the four policies from the cached simulation labels",
    )
    args.add_argument("--jobs", type=int, default=8)
    opt = args.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    if not opt.reuse:
        lab = Lab(opt.jobs, robust=True)
        try:
            generate(lab)
        finally:
            lab.pool.close()
    train(BUNDLE)
    train(MIXED, mixed=True)
