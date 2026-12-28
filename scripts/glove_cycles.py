"""Contact and timing audit of uninterrupted powered and interrupted hand cycles."""

import argparse
import json
from dataclasses import asdict, dataclass, replace
from multiprocessing import get_context
from time import monotonic

import mujoco as mj
import numpy as np
from glove_contact import CUT, Gauge, Test, cases, simulate
from glove_model import write_json
from glove_phase import MARGIN, Sequence
from glove_preload import PRE
from glove_servo import CONTACT_GAINS
from spin import SPEED

CYCLES = PRE / "cycles"


@dataclass(frozen=True)
class Cycle(Test):
    mode: str = "soft_cut"
    shape: str = "empty"
    init: str = "extended"
    duration: float = 2.0
    interruption: int = CUT
    close: str = "last"
    release: str = "thumb"
    jitter_ms: float = 0.0
    rate: float = 0.0
    shell: int = 0
    fade_ms: int = 0
    feedback_ms: int = 400
    blend_ms: int = 0
    damper: float = 1.0
    model: str = "memory"
    control: str = "guarded"

    @property
    def dark(self):
        return self.interruption if self.off else CUT

    @property
    def lead_ms(self):
        return MARGIN


class Monitor(Gauge):
    def __init__(self, m, n):
        super().__init__(m, m.nq == 22)
        self.data = {
            "inter": np.zeros((n, 5)),
            "ring_pinky_N": np.zeros(n),
            "depth": np.zeros((n, 5)),
            "touch": np.zeros((n, 5)),
        }
        self.cover = np.array(["_cover_" in m.geom(i).name for i in range(m.ngeom)])
        self.data["cover_force"] = np.zeros(n)
        self.inter = self.data["inter"]
        self.depth = self.data["depth"]
        self.touch = self.data["touch"]

    def inspect(self, m, d, i):
        for j in range(d.ncon):
            con = d.contact[j]
            a, b = self.axes[con.geom]
            u, v = self.label[a], self.label[b]
            if self.cover[con.geom[0]] or self.cover[con.geom[1]]:
                mj.mj_contactForce(m, d, j, self.force)
                self.data["cover_force"][i] += self.force[0]
            if u == 6 or v == 6:
                continue
            if self.palm[a] or self.palm[b]:
                tag = self.label[b if self.palm[a] else a]
                if tag:
                    mj.mj_contactForce(m, d, j, self.force)
                    self.touch[i, tag - 1] += self.force[0]
                continue
            if u == v:
                continue
            k = max(u, v) - 2 if min(u, v) == 1 else 4
            mj.mj_contactForce(m, d, j, self.force)
            self.inter[i, k] += self.force[0]
            if (u == 4 and v == 5) or (u == 5 and v == 4):
                self.data["ring_pinky_N"][i] += self.force[0]
            self.depth[i, k] = max(-con.dist * 1000.0, self.depth[i, k])


def trial(c):
    seq = Sequence(
        c.empty,
        c.close,
        c.release,
        shell=c.shell,
        seed=c.seed,
        jitter_ms=c.jitter_ms,
        rate=c.rate,
    )
    report, r = simulate(c, sequence=seq, record=Monitor)
    a, b = c.dark, int(r["stop"])
    report["motion"] = seq.stats
    report["reopen_pp_all_deg"] = float(
        np.ptp(np.rad2deg(r["q"][-601:-1, :22]), axis=0).max()
    )
    report["precut_deg"] = np.rad2deg(r["q"][a, :22]).tolist()
    for name, i, j in [
        ("closing", 0, a),
        ("dark", a, b),
        ("handoff", a - c.fade_ms, a) if c.fade_ms else ("handoff", 0, 0),
        ("approach", 0, a - c.fade_ms),
        ("opening", b, len(r["tau"])),
        ("enable", b, b + c.ramp_ms),
        ("stroke", b + c.ramp_ms, len(r["tau"])),
    ]:
        if j <= i:
            continue
        part = slice(i, j)
        inter = r["inter"][part]
        depth = r["depth"][part]
        error = np.abs(np.rad2deg(r["q"][i:j, :22] - r["ref"][part]))
        saturated = abs(r["tau"][part]) >= r["limit"] - 1.0e-6
        f = inter.sum(1)
        report[name] = {
            "motor_cost_Nm2": float((r["tau"][part] ** 2).sum(1).mean()),
            "cover_N": float(r["cover_force"][part].max()),
            "peak_N": float(f.max()),
            "impulse_Ns": float(f.sum() * 0.001),
            "inter_mm": float(depth.max()),
            "thumb_N": float(inter[:, :4].sum(1).max()),
            "thumb_mm": float(depth[:, :4].max()),
            "palm_N": float(r["touch"][part].sum(1).max()),
            "velocity_ratio": float((abs(r["vel"][part]) / SPEED).max()),
            "motor_Nm": float(abs(r["tau"][part]).max()),
            "saturated_ms": int(saturated.any(1).sum()),
            "active_ms": int((f > 0.1).sum()),
            "peak_deg": float(error.max()) if name != "dark" else None,
            "max_digit_N": inter.max(0).tolist(),
            "peak_ms": int(f.argmax()),
        }
    return report, r


def block(group, n, seed):
    rng = np.random.default_rng(seed + 883)
    for i, (_, x, _) in enumerate(cases("random", n, seed)):
        c = Cycle(
            **dict(
                asdict(x), shape="empty", init="extended", mode="soft_cut", duration=2.0
            ),
            jitter_ms=36.0,
            rate=0.06,
        )
        if group == "blackout":
            c = replace(c, interruption=2 * int(rng.integers(5, 890)))
        elif group == "passive":
            c = replace(c, interruption=0, init=["flat", "extended", "ready"][i % 3])
        elif group == "cylinder":
            c = replace(c, shape="cylinder", init="ready")
        elif group == "firm":
            c = replace(c, solver="firmer")
        elif group != "fist":
            raise ValueError(group)
        yield i, c


def runs(n, seed, groups, modes):
    for group in groups:
        if group == "demo":
            items = [
                (0, Cycle()),
                (1, Cycle(solver="firmer")),
                (2, Cycle(shape="cylinder", init="ready")),
                (3, Cycle(interruption=0, init="flat", duration=30.0)),
                (4, Cycle(interruption=600)),
            ]
        else:
            items = block(group, n, seed)
        for i, c in items:
            for mode in modes:
                close, release = mode.split("-")
                if not c.dark and close not in ("last", "guard"):
                    continue
                if c.dark != CUT and close not in ("sync", "last", "guard"):
                    continue
                yield (
                    f"{group}_{i:03}_{mode}",
                    replace(c, close=close, release=release),
                    (group == "demo" or i == 0),
                )


def run_one(params):
    dst, reuse, name, c, store = params
    path = dst / (name + ".json")
    archive = dst / (name + ".npz")
    if reuse and path.exists() and (not store or archive.exists()):
        x = json.loads(path.read_text())
        if {"control": "guarded", **x["test"]} != asdict(c):
            raise ValueError(f"{path} saved with different conditions")
    else:
        x, r = trial(c)
        if store:
            np.savez_compressed(archive, **r)
        write_json(path, x)
    return name, x


def main(opts):
    dst = CYCLES / opts.run
    dst.mkdir(parents=True, exist_ok=True)
    args = [
        (
            dst,
            opts.reuse,
            name,
            replace(
                c,
                solver=opts.solver or c.solver,
                shell=opts.shell,
                system=opts.system,
                model=opts.model,
                control=opts.control,
                damper=opts.damper,
                feedback_ms=opts.feedback_ms,
                blend_ms=opts.blend_ms,
                fade_ms=opts.fade_ms if c.interruption == CUT else 0,
            ),
            record,
        )
        for name, c, record in runs(opts.n, opts.seed, opts.groups, opts.modes)
    ]
    data = {}
    start = monotonic()
    with get_context("spawn").Pool(opts.jobs) as pool:
        for name, x in pool.imap_unordered(run_one, args):
            data[name] = x
            if len(data) % 8 == 0 or len(data) == len(args):
                print(
                    len(data),
                    len(args),
                    name,
                    round(x["stroke_peak_22_deg"], 3),
                    round(monotonic() - start, 2),
                    flush=True,
                )
    write_json(dst / "metrics.json", dict(sorted(data.items())))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="development")
    p.add_argument("--solver", choices=("native", "firmer", "tangent", "noslip"))
    p.add_argument("--shell", type=int, choices=(0, 60, 70, 85), default=0)
    p.add_argument(
        "--system", choices=("preload", "torsion", "spiral"), default="preload"
    )
    p.add_argument("--control", choices=tuple(CONTACT_GAINS), default="guarded")
    p.add_argument("--model", choices=("linear", "elastic", "memory"), default="memory")
    p.add_argument("--damper", type=float, default=1.0)
    p.add_argument("--fade-ms", type=int, default=0)
    p.add_argument("--feedback-ms", type=int, default=400)
    p.add_argument("--blend-ms", type=int, default=0)
    p.add_argument("--n", type=int, default=12)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--seed", type=int, default=192837)
    p.add_argument(
        "--groups", nargs="+", default=["fist", "blackout", "passive", "cylinder"]
    )
    p.add_argument(
        "--modes", nargs="+", default=["sync-sync", "last-thumb", "last-plan"]
    )
    p.add_argument("--reuse", action="store_true")
    main(p.parse_args())
