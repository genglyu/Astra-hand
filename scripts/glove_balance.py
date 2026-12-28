"""Fit each independent preloaded element to a light encoder-only grip.

The per-axis multipliers are frozen before validation. Do not select a
different set according to load mass, geometry or simulated contact.
"""

import argparse
import json
from dataclasses import asdict, dataclass, replace
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from glove_contact import CUT, simulate
from glove_control import Glove
from glove_cycles import block
from glove_hysteresis import nominal, thumb_variant
from glove_isolation import OUT
from glove_model import write_json
from glove_reserve import FixedReserve, Spec, collect
from glove_torsion import ASSISTED

FIT = Path(__file__).resolve().parents[1] / "models/glove/reserve.json"
REG = 0.02**2


class EncoderFit(FixedReserve):
    def __init__(self, spec):
        super().__init__(spec, 50, False)
        self.measure = Glove(thumb_variant(nominal("memory", 0), spec.thumb))
        self.sum_ms = np.zeros(len(ASSISTED))
        self.sum_ss = np.zeros(len(ASSISTED))
        self.sum_mm = np.zeros(len(ASSISTED))
        self.n = 0

    def update(self, y, i, command):
        super().update(y, i, command)
        self.spring = self.measure.torque(y, None)

    def maintain(self, ctl, y, i, t, previous, ff, lead):
        if i >= CUT + 1500:
            # Local setpoints and bias, nominal joint stiffness and the delayed
            # encoder only. No estimates of the real spring or contact load.
            motor = (ctl.kp * (previous - y) + ff)[ASSISTED]
            self.sum_ms += motor * self.spring
            self.sum_ss += self.spring**2
            self.sum_mm += motor**2
            self.n += 1
        return super().maintain(ctl, y, i, t, previous, ff, lead)


def solution(ms, ss):
    return np.clip((ms + 0.5 * REG) / (ss + REG), 0.25, 1.0)


def observe(item):
    _, c = item
    c = Spec(**asdict(c), thumb=0.5, springs=False)
    c = replace(
        c,
        system="spiral",
        mode="powered",
        close="guard",
        release="recover",
        duration=30,
        damper=1.0,
        feedback_ms=230,
        blend_ms=150,
        fade_ms=0,
        control="capped",
    )
    seq = EncoderFit(c)
    simulate(c, sequence=seq)
    return {
        "seed": c.seed,
        "n": seq.n,
        "ms": seq.sum_ms.tolist(),
        "ss": seq.sum_ss.tolist(),
        "mm": seq.sum_mm.tolist(),
    }


def fit(jobs, dest):
    with get_context("spawn").Pool(jobs) as pool:
        attempts = list(pool.imap(observe, block("cylinder", 16, 19164504)))
    count = sum(v["n"] for v in attempts)
    ms, ss, mm = [
        np.sum([v[k] for v in attempts], axis=0) / count for k in ("ms", "ss", "mm")
    ]
    ratio = solution(ms, ss)
    write_json(OUT / "fit/observed.json", attempts)
    write_json(
        dest,
        {
            "joints": ASSISTED.tolist(),
            "ratio": ratio.tolist(),
            "thumb": 0.5,
            "seeds": [v["seed"] for v in attempts],
            "ticks": count,
            "regularization": REG,
        },
    )
    for axis, s, m, alpha in zip(
        ASSISTED, np.sqrt(ss), np.sqrt(mm), ratio, strict=True
    ):
        print(axis, round(float(s), 4), round(float(m), 4), round(float(alpha), 4))


def weights(file=FIT):
    row = json.loads(file.read_text())
    u = np.asarray(row["ratio"], dtype=float)
    if (
        row["joints"] != ASSISTED.tolist()
        or row["thumb"] != 0.5
        or u.shape != ASSISTED.shape
        or not np.all((u >= 0.25) & (u <= 1))
    ):
        raise ValueError("Invalid per-axis settings")
    return tuple(u.tolist())


def absolute(file=FIT):
    """Include the original thumb scaling exactly once in the design."""
    return tuple(
        a * (0.5 if j < 5 else 1.0)
        for j, a in zip(ASSISTED, weights(file), strict=True)
    )


@dataclass(frozen=True)
class Sized(Spec):
    ratios: tuple[float, ...] | None = None


def run(job):
    i, c, kind, ratios, clearance = job
    instance = Sized(**asdict(c), thumb=0.5, springs=kind != "stock", ratios=ratios)
    instance = replace(instance, system="stock" if kind == "stock" else "spiral")
    name = f"{i:03}_{kind}"
    if clearance is not None:
        name += "_period" if clearance else "_fixed"
    return name, collect(
        instance, kind, 50 if kind == "stock" and not c.off else 0, clearance=clearance
    )


def evaluate(o):
    variants = {
        "stock": None,
        "standard": (1.0,) * len(ASSISTED),
        "half": (0.5,) * len(ASSISTED),
        "fitted": weights(o.dest),
    }
    out = OUT / "fit" / o.phase
    out.mkdir(parents=True, exist_ok=True)
    off = o.phase == "off"
    tasks = []
    previous = None
    if o.phase == "counterexample":
        previous = json.loads((OUT / "fit/verify/metrics.json").read_text())
    for i, c in block("cylinder", o.n, o.seed):
        c = replace(
            c,
            control="capped",
            duration=90 if o.phase == "long" else 30,
            solver="tangent" if o.phase == "tangent" else "native",
            mode="soft_cut" if off else "powered",
            fade_ms=520 if off else 0,
            close="guard",
            release="recover",
            damper=1.0,
            feedback_ms=230,
            blend_ms=150,
        )
        for kind, ratios in variants.items():
            if (
                previous is not None
                and previous[f"{i:03}_{kind}"]["travel_excess_deg"] <= 1e-6
            ):
                continue
            if o.phase == "release" and kind not in ("stock", "fitted"):
                continue
            timing = (
                (False, True) if o.phase in ("counterexample", "release") else (None,)
            )
            for setting in timing:
                tasks.append((i, c, kind, ratios, setting))
    records = {}
    with get_context("spawn").Pool(o.jobs) as pool:
        for name, x in pool.imap_unordered(run, tasks):
            if previous is not None and name.endswith("_fixed"):
                key = name.removesuffix("_fixed")
                # JSON round-trip canonicalizes the immutable tuple of ratios.
                again = json.loads(json.dumps(x, allow_nan=False))
                if any(again[k] != v for k, v in previous[key].items()):
                    raise ValueError(f"{key} did not reproduce")
            records[name] = x
            write_json(out / (name + ".json"), x)
            print(
                o.phase,
                len(records),
                len(tasks),
                name,
                x["retained"],
                x["aligned"],
                *[
                    round(x[k], 4)
                    for k in (
                        "static_cost_Nm2",
                        "cycle_Nm2s",
                        "final_normal_N",
                        "rotation_deg",
                        "drift_mm",
                        "travel_excess_deg",
                    )
                ],
                flush=True,
            )
    write_json(out / "metrics.json", dict(sorted(records.items())))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--dest", type=Path, default=FIT)
    p.add_argument(
        "phase",
        choices=(
            "train",
            "verify",
            "tangent",
            "long",
            "off",
            "counterexample",
            "release",
        ),
    )
    p.add_argument("--n", type=int, default=16)
    p.add_argument("--seed", type=int, default=80541261)
    opt = p.parse_args()
    if opt.phase == "train":
        fit(opt.jobs, opt.dest)
    else:
        evaluate(opt)
