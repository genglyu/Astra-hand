"""Generate counterfactual branches from identical simulator states. No learned decisions here."""

import ctypes
import subprocess
import tempfile
from copy import copy
from functools import lru_cache
from pathlib import Path

import mujoco as mj
import numpy as np
from thumb_pause_data import Local, grade
from thumb_trials import reset, score, template

BUILD = Path(__file__).resolve().parents[1] / "outputs/relook"
LIB = BUILD / "librelook.so"


def build():
    BUILD.mkdir(parents=True, exist_ok=True)
    root = Path(mj.__file__).parent
    src = Path(__file__).with_name("thumb_relook_step.cc")
    with tempfile.TemporaryDirectory(dir=BUILD) as tmp:
        lib = Path(tmp) / LIB.name
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O2",
                "-ffp-contract=off",
                "-shared",
                "-fPIC",
                str(src),
                "-I",
                str(root / "include"),
                str(next(root.glob("libmujoco.so.*"))),
                "-o",
                str(lib),
            ],
            check=True,
        )
        lib.replace(LIB)
    step.cache_clear()


@lru_cache
def step():
    f = ctypes.CDLL(str(LIB)).advance_hand
    ptr = ctypes.c_void_p
    f.argtypes = [
        ptr,
        ptr,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ptr,
        ptr,
        ptr,
        ptr,
        ptr,
        ctypes.c_int,
        ctypes.c_int,
        ptr,
    ]
    f.restype = ctypes.c_int
    return f


class Fork:
    def __init__(self, case, z, tick):
        seed, group, mode, sub, _delay, _eta = case
        self.case = case
        self.sub = sub
        m = self.m = copy(template())
        d, self.flow = reset(m, group, seed, sub)
        self.pen = m.geom("barrel").id
        self.pivot = m.body("right_thumb_DP").id
        self.names = [m.joint(i).name for i in range(22)]
        self.groups = np.full(m.nbody, -1, dtype=np.int32)
        for i in range(m.nbody):
            name = m.body(i).name
            for g, label in enumerate(("thumb_DP", "index", "middle", "thumb")):
                if label in name:
                    self.groups[i] = g
                    break
        sensor = self.sensor = Local(seed, mode, sub, group == "mix")
        self.s = np.zeros((2000 * sub, 68))
        self.initial = d.qpos.copy()
        # Match the exact startup, including the nominal calibration reference.
        for i in range(21 * sub):
            t = i // sub
            if i % sub == 0:
                sensor(t, m, d)
            m.opt.wind[:] = self.flow[0]
            d.ctrl[:] = z[t]
            mj.mj_step(m, d)
            row = self.s[i]
            row[:29] = d.qpos
            row[29:57] = d.qvel
            row[57:60] = d.xipos[self.pivot]
            row[60] = d.sensordata[0]
            w = np.empty(6)
            for j, c in enumerate(d.contact):
                if c.efc_address < 0:
                    continue
                mj.mj_contactForce(m, d, j, w)
                for side in range(2):
                    g = self.groups[m.geom_bodyid[c.geom[side]]]
                    if 0 <= g <= 2:
                        row[65 + g] += w[0]
                    if c.geom[1 - side] == self.pen:
                        row[61 + {0: 0, 1: 1, 2: 2, 3: 0, -1: 3}[g]] += w[0]
        self.d = d
        self.tick = tick
        self.pre = z[:tick].copy()
        self.run(d, z, 21, tick)

    def run(self, d, z, start, end):
        s = self.sensor
        a = (z, s.error, s.trim, self.flow)
        if (
            any(x.dtype != np.float64 or not x.flags.c_contiguous for x in a)
            or z.shape != (len(z), 22)
            or end > len(z)
        ):
            raise ValueError("unexpected control layout")
        code = step()(
            self.m._address,
            d._address,
            start,
            end,
            self.sub,
            *(x.ctypes.data for x in a),
            self.groups.ctypes.data,
            self.pen,
            self.pivot,
            self.s.ctypes.data,
        )
        if code:
            raise RuntimeError((self.case, code))

    def evaluate(self, z, hold, shift, keep=False):
        if not np.array_equal(self.pre, z[: self.tick]):
            raise ValueError("different history")
        d = copy(self.d)
        self.run(d, z, self.tick, len(z))
        seed, group, _mode, sub, *_ = self.case
        st = self.s[: len(z) * sub]
        q = np.vstack((self.initial, st[:, :29]))
        if not np.isfinite(q).all():
            raise RuntimeError(self.case)
        mj.mj_kinematics(self.m, d)
        mj.mj_comPos(self.m, d)
        pivot = np.vstack((st[:, 57:60], d.xipos[self.pivot]))
        sides = st[:, 62:64]
        load = np.c_[st[:, 61], sides.sum(1), st[:, 64]]
        r, t = score(
            ("refined", group, seed, sub, -1),
            True,
            q,
            st[:, 29:57],
            pivot,
            load,
            min(0, st[:, 60].min()),
            z,
            self.names,
            prefix_ms=len(z) - 1150,
        )
        n = min(1001, len(z))
        sensor = self.sensor
        sensor.pad[1:n] = np.round(
            np.clip(
                sensor.jitter[1:n] + st[sub - 1 : (n - 1) * sub : sub, 65:68], 0, 20
            ),
            3,
        )
        result = grade(self.case, hold, shift, r, t, sensor, sides)
        return (result, t, sides) if keep else result


if __name__ == "__main__":
    build()
