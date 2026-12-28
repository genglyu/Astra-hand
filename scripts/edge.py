"""Inference and observation model for the Wave 01 Charge residual controller."""

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "models" / "charge.npz"
MIXED = ROOT / "models" / "charge_mixed.npz"
# Times in ms. Commands are held for two 1 ms physics steps.
GATES = (460, 740, 920, 1100)
COLS = np.array([5, 6, 7, 9, 10, 11])
LAGS = np.arange(60, 3, -8)
MODES = ("joint", "binary", "delayed", "force")
LIMIT = np.array([0.0004, 0.001, 0.0006, 0.009, 0.009])
NOISE_Q = 0.0005
NOISE_F = 0.05
BINARY_N = 0.2


def draw(n, seed, amp=1.0):
    rng = np.random.default_rng(seed)
    return rng.uniform(-1.0, 1.0, (n, 5)) * LIMIT * amp


def initial(d, delta):
    q = np.tile(np.r_[0.0, d.qpos, d.qvel], (len(delta), 1))
    q[:, 23:26] += delta[:, :3]
    rot = Rotation.from_rotvec(np.column_stack((np.zeros(len(q)), delta[:, 3:])))
    q[:, 26:30] = (rot * Rotation.from_quat(q[:, 26:30], scalar_first=True)).as_quat(
        scalar_first=True
    )
    return q


def hold(u):
    return u[::2].repeat(2, axis=0)[: len(u)]


def features(q, f, mode):
    # Only encoder histories and, if available, four scalar side pad signals.
    x = q.reshape(*q.shape[:-2], -1)
    if mode == "joint":
        return x
    if mode == "binary":
        z = f >= BINARY_N
    elif mode in ("force", "delayed"):
        if mode == "delayed":
            f = f[..., :-2, :]
        z = np.log1p(np.clip(f, 0, 40))
    else:
        raise ValueError(mode)
    return np.concatenate((x, z.reshape(*f.shape[:-2], -1)), axis=-1)


def load(path=BUNDLE):
    with np.load(path, allow_pickle=False) as disk:
        return {k: disk[k] for k in disk.files}


def predict(net, mode, gate, x):
    prefix = f"{mode}{gate}_"
    h = np.clip(
        (x.astype(np.float32) - net[prefix + "mu"]) * net[prefix + "scale"], -5, 5
    )
    for l in range(3):
        h = h @ net[prefix + f"w{l}"] + net[prefix + f"b{l}"]
        if l < 2:
            h = np.maximum(h, 0)
    return h


def select(net, mode, gate, q, f):
    if mode == "fixed":
        return 0
    if mode == "tuned":
        return int(net["tuned"][gate])
    return int(np.argmax(predict(net, mode, gate, features(q, f, mode))))


def apply_action(u, net, gate, choice):
    start = GATES[gate]
    targets = net[f"bank{gate}"][choice].repeat(2, axis=0)
    u[start : start + len(targets), COLS] = targets


class Controller:
    """Simulation adapter. No pen state, contacts by object ID or future samples."""

    gates = GATES

    def __init__(self, net, mode, seed, noise_q=NOISE_Q):
        self.net = net
        self.mode = mode
        self.noise_q = noise_q
        self.rng = np.random.default_rng(seed)
        self.gain = self.rng.uniform(0.95, 1.05, 4)
        self.choices = []

    def steer(self, i, u, encoders, normal):
        gate = GATES.index(i)
        q = encoders[i - LAGS][:, COLS] + self.rng.normal(
            scale=self.noise_q, size=(len(LAGS), len(COLS))
        )
        # Draw the same random samples for paired trials, even if no pad is used.
        noise = self.rng.normal(scale=NOISE_F, size=(len(LAGS), 4))
        f = None
        if self.mode in ("binary", "delayed", "force"):
            f = normal[i - LAGS - 1] * self.gain + noise
        j = select(self.net, self.mode, gate, q, f)
        self.choices.append(j)
        if self.mode != "fixed":
            if gate == 0:
                base = self.net["robust"].repeat(2, axis=0)
                u[i : i + len(base), COLS] = base
            apply_action(u, self.net, gate, j)
