"""Camera-only policy. Predict the current state at a control gate from older RGB(D) data."""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
import argparse
import hashlib
from dataclasses import replace
from time import monotonic

import numpy as np
from camera_edge import decide
from edge import COLS, GATES, apply_action
from hand import ROOT, axis
from sight import SETUPS, Linear, exposures, extract, sensor_noise
from sight_bank import BANK, EXPOSURES, SOURCE
from weighted import fixed

NET = ROOT / "models" / "camera_control.npz"
MODES = ("bands50", "mono25", "mono50", "mono100", "outer50", "wrist", "rgb", "rig")


def schedule(mode, gate):
    t = GATES[gate]
    times = exposures(replace(SETUPS[mode], n=8), t)
    result = {c: v[v >= t - 80] for c, v in times.items()}
    assert all(len(v) and set(t - v) <= set(EXPOSURES[c]) for c, v in result.items())
    return result


def input_vector(mode, gate, reader):
    times = schedule(mode, gate)
    # Only the end bands and silhouette are needed for Charge. Axial orientation
    # does not alter the inertial behavior of the circular, coaxially weighted pen.
    config = SETUPS[mode]
    return extract(config, times, reader)[0]


class Clock:
    """Select the lowest mean log-loss candidate at each gate, independent of the trial."""

    gates = GATES
    mode = "clock"

    def __init__(self, net):
        self.net = net
        self.choices = []

    def steer(self, i, u, *unused):
        g = GATES.index(i)
        if g == 0:
            nominal = self.net["robust"].repeat(2, axis=0)
            u[i : i + len(nominal), COLS] = nominal
        choice = int(self.net["clock"][g])
        self.choices.append(choice)
        apply_action(u, self.net, g, choice)


class Feedback:
    gates = GATES
    vision_only = True

    def __init__(self, net, mode):
        self.mode = mode
        self.net = net
        self.choices = []
        self.forecasts = []
        self.cost_us = []

    def steer(self, i, u, *, pixels):
        g = GATES.index(i)
        if g == 0:
            nominal = self.net["robust"].repeat(2, axis=0)
            u[i : i + len(nominal), COLS] = nominal
        tick = monotonic()
        x = input_vector(self.mode, g, lambda c, t: pixels[c])
        obs, choice = decide(self.net, self.mode, g, x)
        self.cost_us.append((monotonic() - tick) * 1e6)
        self.choices.append(choice)
        self.forecasts.append(obs)
        apply_action(u, self.net, g, choice)


def targets(data):
    # Teacher states at the decision time. Data for training only.
    x = data["x"]
    earlier = data["q"][:, 3, 6:]
    assert x.shape[1] == 58
    return np.column_stack(
        [
            x[:, 23:26],
            axis(x[:, 26:30]),
            x[:, 52:55],
            x[:, 1 + COLS],
            x[:, 30 + COLS],
            earlier[:, 22:25],
            axis(earlier[:, 25:]),
        ]
    )


def fit(net, mode, g, masks, marks, y, loss, reps):
    from learn import regress

    t = GATES[g]
    rng = np.random.default_rng(934812 + g)

    def sample():
        def read(c, times):
            ix = (80 + times - t) // 10
            m = sensor_noise(marks[:, ix, c], rng)
            return m, masks[:, ix, c]

        return input_vector(mode, g, read)

    # Keep time-aligned full state labels exclusively on the teacher side.
    x = sample()
    cases = np.arange(len(x))
    obs = np.zeros_like(y)
    for part in range(4):
        fit = cases % 4 != part
        model = Linear.fit(x[fit], y[fit], alpha=15.0, threshold=0.025)
        obs[~fit] = model(x[~fit])
    model = Linear.fit(x, y, alpha=15.0, threshold=0.025)
    model.export(net, f"{mode}{g}_tracker_")
    features = np.stack([obs] + [model(sample()) for _ in range(reps - 1)], axis=1)
    regress(net, g, mode, features.reshape(-1, features.shape[-1]), loss, reps)
    return np.median(np.linalg.norm(obs[:, :3] - y[:, :3], axis=1)) * 1e3, len(
        model.keep
    )


def train(modes, reps, path):
    start = monotonic()
    net = fixed()
    net["clock"] = np.zeros(len(GATES), dtype=int)
    for g, t in enumerate(GATES):
        source = SOURCE / f"data{g}.npz"
        with np.load(BANK / f"gate{g}.npz") as d, np.load(source) as labels:
            if hashlib.sha256(source.read_bytes()).hexdigest() != str(
                d["source_sha256"]
            ):
                raise RuntimeError(
                    "Counterfactual bank changed. Regenerate sight-bank."
                )
            net[f"bank{g}"] = d["bank"]
            loss = d["loss"]
            net["clock"][g] = np.log(0.18 + loss).mean(0).argmin()
            masks = d["masks"]
            marks = d["marks"]
            y = targets(labels)
            assert np.allclose(labels["x"][:, 0], t * 0.001)
        for mode in modes:
            mm, dims = fit(net, mode, g, masks, marks, y, loss, reps)
            print(
                g,
                mode,
                "cross-fit mm",
                round(mm, 3),
                "features",
                dims,
                "s",
                round(monotonic() - start, 1),
                flush=True,
            )
    net["modes"] = np.array(modes)
    net["reps"] = reps
    path.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(path, **net)
    print(path, "bytes", path.stat().st_size, flush=True)


if __name__ == "__main__":
    from pathlib import Path

    p = argparse.ArgumentParser()
    p.add_argument("--modes", choices=MODES, nargs="+", default=MODES)
    p.add_argument("--reps", type=int, default=4)
    p.add_argument("--out", type=Path, default=NET)
    args = p.parse_args()
    train(args.modes, args.reps, args.out)
