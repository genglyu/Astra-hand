"""An untethered, end-loaded pen. Each policy gets only its declared measurements."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from demo import OUT, charge, save, simulate
from edge import (
    BINARY_N,
    COLS,
    GATES,
    LAGS,
    NOISE_F,
    NOISE_Q,
    apply_action,
    load,
    predict,
)
from hand import ROOT, axis, model
from marker_camera import Camera, sample_mask

OUTPUT = OUT / "v3"
POLICY = ROOT / "models" / "weighted.npz"
POLICIES = ("blind", "joint", "binary", "vision25", "vision50", "vision", "fusion")
VISUAL = {"vision25": 40, "vision50": 20, "vision": 10, "fusion": 10}


def readings(net, mode, g, q=None, bits=None, pixels=None):
    """The complete small model front end. No object transforms or contact forces."""
    parts = []
    if not mode.startswith("vision"):
        parts.append(q.reshape(*q.shape[:-2], -1))
    if mode == "binary":
        parts.append(bits.reshape(*bits.shape[:-2], -1))
    if mode in VISUAL:
        mask = pixels[..., 2:3]
        uv = (
            pixels[..., :2] - net[f"uv{g}"][sample_mask(GATES[g], VISUAL[mode])]
        ) * mask
        vis = np.concatenate([uv, mask], axis=-1)
        parts.append(vis.reshape(*vis.shape[:-3], -1))
    return np.concatenate(parts, axis=-1)


class Policy:
    gates = GATES

    def __init__(self, net, mode, seed=0, noise_q=NOISE_Q):
        self.mode = mode
        self.net = net
        self.seed = seed
        self.noise_q = noise_q
        self.rng = np.random.default_rng(seed)
        self.gain = self.rng.uniform(0.95, 1.05, 4)
        self.choices = []
        self.bits = []

    def steer(self, i, u, encoders, normal, *, pixels=None):
        g = GATES.index(i)
        if g == 0:
            base = self.net["robust"].repeat(2, axis=0)
            u[i : i + len(base), COLS] = base
        if self.mode == "blind":
            self.choices.append(0)
            return
        q = bits = None
        if not self.mode.startswith("vision"):
            q = encoders[i - LAGS][:, COLS] + self.rng.normal(
                scale=self.noise_q, size=(len(LAGS), len(COLS))
            )
            noise = self.rng.normal(scale=NOISE_F, size=(len(LAGS), 4))
            if self.mode == "binary":
                bits = (normal[i - 1 - LAGS] * self.gain + noise) >= BINARY_N
                self.bits.append(bits)
        x = readings(self.net, self.mode, g, q, bits, pixels)
        j = int(predict(self.net, self.mode, g, x).argmax())
        self.choices.append(j)
        apply_action(u, self.net, g, j)


def fixed():
    return {"robust": load(ROOT / "controls" / "robust.npz")["targets"]}


def build(mode="blind", slug_mm=49):
    # With no pads the MuJoCo model itself has zero touch sensors.
    return model(mode == "binary", slug_mm=slug_mm)


def trial(
    m,
    net,
    mode="blind",
    *,
    seed=527,
    center=True,
    axial_error_mm=0.0,
    delta=None,
    cam_opts=None,
    noise_q=NOISE_Q,
    sensor=None,
):
    d = mj.MjData(m)
    charge(m, d)
    pen = m.body("pen")
    balance = float(pen.ipos[2])
    shift = (-balance if center else 0.0) + axial_error_mm * 0.001
    start = np.r_[shift * axis(d.qpos[25:]), 0.0, 0.0]
    if delta is not None:
        start += np.asarray(delta)
    ctrl = Policy(net, mode, seed, noise_q)
    camera = sensor
    if camera is None and mode in VISUAL:
        camera = Camera(m, seed, period_ms=VISUAL[mode], **(cam_opts or {}))
    r, data = simulate("charge", m, controller=ctrl, camera=camera, delta=start)
    r.update(
        task="weighted",
        offset_mm=float(start[1] * 1000),
        insert_offset_mm=round(float(m.geom("insert").pos[2]) * 1000, 6),
        com_offset_mm=round(balance * 1e3, 6),
        initial_axial_shift_mm=round(shift * 1e3, 6),
        inertia_kg_m2=pen.inertia.tolist(),
        sensors_in_model=m.nsensor,
        seed=seed,
    )
    q = data["qpos"]
    data["com_m"] = q[:, 22:25] + axis(q[:, 25:]) * balance
    if ctrl.bits:
        data["switch_bits"] = np.asarray(ctrl.bits, dtype=np.uint8)
    return r, data


def contrasts():
    net = fixed()
    results = []
    for z in [49, -49]:
        m = build(slug_mm=z)
        for center in [False, True]:
            r, data = trial(m, net, center=center)
            results.append(r)
            if z == 49 and center:
                save("weighted", r, data, OUTPUT)
    OUTPUT.mkdir(exist_ok=True, parents=True)
    (OUTPUT / "balance.json").write_text(json.dumps(results, indent=2) + "\n")
    return results


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("--mode", choices=POLICIES, default="blind")
    arg.add_argument("--insert-mm", type=float, default=49)
    arg.add_argument("--no-compensation", action="store_true")
    arg.add_argument(
        "--offset-mm", type=float, default=0, help="Lateral placement error"
    )
    arg.add_argument(
        "--axial-error-mm",
        type=float,
        default=0,
        help="Placement error along the pen axis",
    )
    arg.add_argument("--seed", type=int, default=527)
    arg.add_argument("--model", type=Path, default=POLICY)
    opt = arg.parse_args()
    if (
        not np.isfinite([opt.insert_mm, opt.offset_mm, opt.axial_error_mm]).all()
        or abs(opt.insert_mm) > 57
    ):
        arg.error("Please use a finite placement and an insert centre in [-57,57] mm.")
    m = build(opt.mode, opt.insert_mm)
    net = fixed() if opt.mode == "blind" else load(opt.model)
    r, data = trial(
        m,
        net,
        opt.mode,
        seed=opt.seed,
        center=not opt.no_compensation,
        axial_error_mm=opt.axial_error_mm,
        delta=[0, opt.offset_mm * 0.001, 0, 0, 0],
    )
    print(json.dumps(r, indent=2))
    save("weighted", r, data, OUT / "trial")
    raise SystemExit(0 if r["passed"] else 1)
