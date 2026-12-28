"""Fixed-clamp outward arches. Dimensional stacks, energy, stress and branch checks."""

import argparse
import json
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from glove_arch import Arch
from glove_elastic import OUT, calibration_path

BASE = OUT / "clamped"


@dataclass(frozen=True)
class Pack:
    key: str
    description: str
    minimum: float
    maximum: float
    count: int
    first: Arch
    da: float
    dh: float
    dl: float
    grip: float
    curved: bool = False

    def layer(self, j):
        b = self.first
        a = b.a + j * self.da
        h = b.h + j * self.dh
        length = b.length + j * self.dl
        k = 2 * b.beta / length if self.curved else b.curvature
        return replace(b, a=a, h=h, length=length, curvature=k)

    def spec(self):
        return json.dumps(asdict(self), sort_keys=True)

    def tabs(self, xy, q, j):
        arc = self.layer(j)
        c = np.array([np.cos(arc.beta), np.sin(arc.beta)])
        v = c * self.grip
        phi = -q - arc.beta
        w = self.grip * np.array([np.cos(phi), np.sin(phi)])
        return np.vstack([xy[0] - v, xy, xy[-1] + w])

    def trace(self, q, j):
        return self.tabs(positions(self, q)[j], q, j)


# Increasing exit offsets keep the free arches apart. Each strip has its
# own cut length. A stack is not a bonded laminate and has no free tail.
ROOT = Pack(
    "mc",
    "long MCP flexion",
    -10.0,
    90.0,
    10,
    Arch(19.5, 30.2, 100.0, 18.0, 7.6, 0.10, 0.0),
    0.58,
    0.16,
    1.56,
    3.6,
)
MIDDLE = Pack(
    "ip",
    "long PIP flexion",
    0.0,
    100.0,
    6,
    Arch(13.8, 15.25, 61.0, 14.0, 7.2, 0.07, 0.0),
    0.30,
    0.23,
    0.94,
    3.6,
)
THUMB = Pack(
    "tm",
    "thumb MCP flexion",
    -30.0,
    80.0,
    7,
    Arch(19.0, 25.9, 91.0, 17.0, 8.4, 0.08, 0.0),
    0.95,
    0.045,
    2.30,
    3.2,
)
TIP = Pack(
    "ti",
    "thumb IP flexion",
    0.0,
    100.0,
    5,
    Arch(11.8, 15.0, 55.0, 14.0, 7.0, 0.06, 0.0),
    0.30,
    0.22,
    0.95,
    3.4,
)
# The thumb basal return insert has a genuine curved stress-free state.
# At q=0 its chord is 2a and its tangent angles are +/- beta.
BETA = 105.53458434498732
BASAL = Pack(
    "tc",
    "thumb basal spread return",
    -20.0,
    20.0,
    8,
    Arch(17.0, 33.2, 65.0, BETA, 8.0, 0.12, 2.0 * np.deg2rad(BETA) / 65.0),
    0.39,
    0.0,
    0.39 * 65.0 / 17.0,
    3.2,
    True,
)
PACKS = (ROOT, MIDDLE, THUMB, TIP, BASAL)


@lru_cache(maxsize=10)
def bank(pack):
    path = BASE / "law" / (pack.key + ".npz")
    with np.load(calibration_path(path), allow_pickle=False) as data:
        if data["spec"].item() != pack.spec():
            raise ValueError(f"Rebuild {pack.key} after changing geometry")
        return dict(data)


def interpolate(data, q, field):
    angles = data["angles"]
    t = float(
        np.clip((q - angles[0]) / (angles[1] - angles[0]), 0.0, len(angles) - 1.0)
    )
    i = min(len(angles) - 2, int(t))
    return data[field][i] * (1.0 - (t - i)) + data[field][i + 1] * (t - i)


def positions(pack, q):
    """Both ends follow their clamps, including compliant stop overtravel.

    Keep the force calibration unchanged. The final mesh cannot be frozen at
    the tabulated endpoint when a soft joint limit yields in the simulation.
    """
    data = bank(pack)
    if data["angles"][0] <= q <= data["angles"][-1]:
        return interpolate(data, q, "positions")
    return np.stack(
        [
            pack.layer(j).solve(q, int(data["n"]), stability=False)["xy"]
            for j in range(pack.count)
        ]
    )


def curve(pack, n=96, step=1.0):
    import shapely as sh

    angles = np.deg2rad(
        np.linspace(
            pack.minimum,
            pack.maximum,
            1 + round((pack.maximum - pack.minimum) / step),
        )
    )
    stored = []
    seeds = [None] * pack.count
    for k, q in enumerate(angles):
        states = []
        profiles = []
        for j in range(pack.count):
            arc = pack.layer(j)
            state = arc.solve(q, n, seed=seeds[j])
            seeds[j] = state["seed"]
            # In the neutral curved pose the continuum circular section
            # is stress-free. The discrete error is also recorded separately.
            path = sh.LineString(pack.tabs(state["xy"], q, j))
            if not path.is_simple:
                raise ValueError((pack.key, k, j, "loop"))
            profiles.append(path)
            states.append(state)
        gaps = np.array(
            [
                profiles[j].distance(profiles[j + 1]) - pack.first.gauge
                for j in range(pack.count - 1)
            ]
        )
        stored.append(
            {
                "positions": [s["xy"] for s in states],
                "torques": [s["torque"] for s in states],
                "energies": [s["energy"] for s in states],
                "stress": [np.max(s["stress"]) for s in states],
                "curvature": [s["curvature"] for s in states],
                "load": [s["force"] for s in states],
                "margin": [s["margin"] for s in states],
                "gap": gaps,
                "apex": [s["apex"] for s in states],
                "residual": [s["residual"] for s in states],
                "end_moment": [s["end_moment_Nmm"] for s in states],
                "out_min": [s["rise"] for s in states],
            }
        )
    data = {k: np.stack([r[k] for r in stored]) for k in stored[0]}
    data["angles"] = angles
    data["spec"] = pack.spec()
    data["n"] = n
    data["torque"] = data["torques"].sum(axis=1)
    data["energy"] = data["energies"].sum(axis=1)
    return data


def overview(pack, x):
    q = x["angles"]
    t = x["torque"]
    j = np.argmin(x["gap"])
    k, j = np.unravel_index(j, x["gap"].shape)
    i = np.argmin(abs(q))
    bend_error = abs(x["out_min"]).max()
    idx = np.linspace(0, len(q) - 1, 6).round().astype(int)
    return {
        "spec": asdict(pack),
        "n": int(x["n"]),
        "peak_MPa": float(np.max(x["stress"])),
        "min_stability": float(np.min(x["margin"])),
        "min_gap_mm": float(np.min(x["gap"])),
        "gap_at_deg": float(np.rad2deg(q[k])),
        "gap_pair": [int(j + 1), int(j + 2)],
        "peak_force_N": float(np.max(x["load"].sum(1))),
        "peak_end_moment_Nmm": float(np.max(np.sum(abs(x["end_moment"]), 1))),
        "max_inward_mm": float(bend_error),
        "residual": float(x["residual"].max()),
        "arch_height_mm": [float(x["apex"].min()), float(x["apex"].max())],
        "release_J": float(x["energy"][i] - x["energy"][-1]),
        "zero_Nm": float(t[i]),
        "angles_deg": np.rad2deg(q[idx]).tolist(),
        "torques_Nm": t[idx].tolist(),
        "torque_range_Nm": [float(t.min()), float(t.max())],
        "min_tangent_stiffness": float(np.min(-np.diff(t) / np.diff(q))),
        "fixed_span_mm": [pack.layer(j).length for j in range(pack.count)],
        "cut_mm": [pack.layer(j).length + pack.grip * 2 for j in range(pack.count)],
    }


def create(job):
    pack, n, step, folder = job
    x = curve(pack, n, step)
    result = overview(pack, x)
    path = folder / pack.key
    np.savez_compressed(path.with_suffix(".npz"), **x)
    path.with_suffix(".json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(
        pack.key,
        "stress, gap, inward, stability, force, torque",
        np.round(
            [
                result[k]
                for k in (
                    "peak_MPa",
                    "min_gap_mm",
                    "max_inward_mm",
                    "min_stability",
                    "peak_force_N",
                )
            ],
            4,
        ),
        np.round(result["torques_Nm"], 4),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=96)
    p.add_argument("--step", type=float, default=1.0)
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--out", type=Path, default=BASE / "law")
    p.add_argument("--key", nargs="+")
    o = p.parse_args()
    o.out.mkdir(exist_ok=True, parents=True)
    args = [(s, o.n, o.step, o.out) for s in PACKS if not o.key or s.key in o.key]
    with get_context("spawn").Pool(o.jobs) as pool:
        pool.map(create, args, chunksize=1)
