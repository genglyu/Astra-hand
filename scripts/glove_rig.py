"""Instrumented nonfunctional ballast gauges for comparing passive hand designs.

An unactuated, one-piece bench gauge on a lowering table. No active force
sources. A sealed short gauge and two identical balance beams with the same
mass but different ballast locations. Motion after release is gravity only.
"""

import json
from dataclasses import dataclass
from functools import lru_cache
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from demo import check_commands
from glove_control import Glove
from glove_elastic import calibration_path
from glove_model import OUT, curves, install, vec
from glove_shapes import OUTLINES, silhouette
from hand import wave_xml
from pen_lab import compact
from spin import HIGH, LOW, SPEED
from spring_bench import GRIP, OFF, OPEN, ramp

SHAPES = ("short", "near", "far")
CONDITIONS = ("stock", "full", "center", "free")
T0 = 1600
RAISE = 900
LATER = 2700
RETURN = 750
LABELS = ("palm", "thumb", "index", "middle", "ring", "pinky", "support")
OPEN_GAUGE = OPEN.copy()
OPEN_GAUGE[5:9] = [0.18, -0.05, 0.11, 0.04]
CLOSED = GRIP.copy()
CLOSED[5:9] = OPEN_GAUGE[5:9]


@dataclass(frozen=True)
class Trial:
    shape: str = "short"
    design: str = "center"
    mass: float = 0.18
    mu: float = 0.68
    drag: float = 0.0
    scale: float = 1.0
    damp: float = 0.0
    fraction: float = 1.0
    cut: bool = False
    angle: float = 0.0
    duration: float = 5.0
    fric: float = 1.0
    finger: bool = True
    offset: float = 0.0
    roll: float = 0.0
    ratio: float = 5.0
    system: str = "slide"
    radius: float = 24.0

    def __post_init__(self):
        if self.shape not in (*SHAPES, "cylinder", *OUTLINES) or self.design not in (
            *CONDITIONS,
            "mass_only",
            "leaf",
            "side",
        ):
            raise ValueError((self.shape, self.design))

    @property
    def index(self):
        return self.design if self.design in CONDITIONS else "center"


@lru_cache(maxsize=8)
def masses(name, system="slide"):
    if system != "slide":
        return json.loads(
            calibration_path(
                OUT / "clamped" / "model" / f"right_{name}_{system}.json"
            ).read_text()
        )
    return json.loads((OUT / "model" / ("right_" + name + ".json")).read_text())


def handle(radius=24.0):
    # Match the earlier round test cylinder. Equal diameter on all three gauges.
    a = np.linspace(0.0, np.pi * 2, 40, endpoint=False)
    return (
        np.vstack(
            [
                np.column_stack(
                    [radius * np.cos(a), np.full(40, y), radius * np.sin(a)]
                )
                for y in [-66.0, 58.0]
            ]
        )
        * 0.001
    )


def bar(length, w, h, bevel):
    v = []
    for s in [-1.0, 1.0]:
        for x in [-1.0, 1.0]:
            for y in [-1.0, 1.0]:
                for a, b in [(w - bevel, h), (w, h - bevel)]:
                    v.append([x * a, y * b, s * length])
    return np.array(v) * 0.001


def gauge(shape, radius=24.0):
    if silhouette(shape):
        from glove_prop191 import gauge as original
        from glove_shapes import gauge as sized

        if radius != 24.0:
            raise ValueError("The test profile has a fixed, non-circular grip")
        return list(original() if shape == "qbz191" else sized(shape))
    if shape == "cylinder":
        return [("grip", handle(radius), [0, 0, 0], 1.0, "coal")]
    if shape == "short":
        top = [
            ("housing", bar(66, 17, 16, 4), [0, 74, 41], 0.22, "orange"),
            ("cap", bar(8, 17, 16, 4), [0, 74, 115], 0.04, "ice"),
        ]
        base = 0.74
    else:
        top = [
            ("housing", bar(110, 15, 12, 3), [0, 70, 85], 0.12, "orange"),
            (
                "datum",
                bar(14, 20, 18, 4),
                [0, 70, 27],
                0.46 if shape == "near" else 0.06,
                "teal",
            ),
            (
                "remote",
                bar(14, 20, 18, 4),
                [0, 70, 166],
                0.46 if shape == "far" else 0.06,
                "teal",
            ),
        ]
        base = 0.36
    return [("grip", handle(radius), [0, 0, 0], base, "coal")] + top


def assembly(c, *, visual=False, empty=False):
    root = wave_xml()
    if not visual:
        compact(root)
    if c.design != "stock":
        install(root, masses(c.index, c.system))
    world = root.find("worldbody")
    a = np.deg2rad(c.angle)
    root.find("option").set("gravity", vec([0.0, -9.81 * np.cos(a), 9.81 * np.sin(a)]))
    if empty:
        return root
    tool = ET.SubElement(
        world, "body", name="gauge", pos=vec([0.047, 0.0, 0.078 + 0.001 * c.offset])
    )
    ET.SubElement(tool, "freejoint", name="mobile")
    for name, v, p, f, color in gauge(c.shape, c.radius):
        ET.SubElement(root.find("asset"), "mesh", name=name, vertex=vec(v.ravel()))
        piece = ET.SubElement(
            tool,
            "geom",
            type="mesh",
            name="sample_" + name,
            mesh=name,
            pos=vec(np.array(p) * 0.001),
            priority="1",
            condim="4",
            mass=str(c.mass * f),
            friction=f"{c.mu} .001 .0002",
            solref=".004 1",
        )
        if silhouette(c.shape):
            from glove_prop191 import PAINT

            piece.set("rgba", PAINT[color])
    if c.shape in ("qbz191", "long191") and visual:
        from glove_prop191 import style

        style(tool)
    bench = ET.SubElement(
        world, "body", name="bench", mocap="true", pos=".047 -.072 .078"
    )

    def support(name, pos, size):
        ET.SubElement(
            bench,
            "geom",
            name=name,
            type="box",
            pos=pos,
            size=size,
            priority="2",
            condim="4",
            friction=".75 .0008 .0001",
            solref=".003 1",
        )

    if silhouette(c.shape):
        # Two independent bearing surfaces on the same descending stage.
        # Leave the curved lower part of the solid free to hang between them.
        support("platen", "0 0 -.012", ".05 .006 .046")
        rest = OUTLINES[c.shape]
        support(
            "cradle",
            vec([rest.offset * 0.001, 0.065, rest.rest * 0.001]),
            vec([rest.halfwidth * 0.001, 0.065, rest.halfspan * 0.001]),
        )
    else:
        support("platen", "0 0 .078", ".12 .006 .195")
    if c.shape in ("near", "far"):
        # Separate outboard rest on the same table. Both supports leave
        # with the table before the instrumented holding interval.
        support("cradle", "0 .06499 .188", ".031 .06499 .006")
    ET.SubElement(
        world,
        "geom",
        name="floor",
        type="plane",
        size=".6 .6 .01",
        pos="0 -1.10 0" if silhouette(c.shape) else "0 -.34 0",
        quat="1 -1 0 0",
        friction=".75 .0008 .0001",
    )
    return root


@lru_cache(maxsize=1)
def native_kv():
    # Wave specifies a damping ratio, which MuJoCo resolves from the
    # assembled inertia. Hold actual PD gains fixed across the comparison.
    m = mj.MjModel.from_xml_string(ET.tostring(compact(wave_xml()), encoding="unicode"))
    return m.actuator_biasprm[:, 2].copy()


def fixed_branches(xml):
    """Keep the palm fixed and give each digit its own world-fixed root.

    This is a numerical control condition. It is equivalent only when
    the mounting body has the identity transform and no free motion.
    """
    world = xml.find("worldbody")
    base = world.find("body[@name='right_hand_C_MC']")
    if (
        base is None
        or base.attrib != {"name": "right_hand_C_MC", "pos": "0 0 0"}
        or base.find("joint") is not None
        or base.find("freejoint") is not None
        or len(base.findall("body")) != 5
    ):
        raise ValueError("Only valid on the fixed identity palm")
    after = list(world).index(base) + 1
    for i, child in enumerate(base.findall("body")):
        base.remove(child)
        world.insert(after + i, child)


def scene(c, *, empty=False, shell=0, split_palm=False):
    xml = assembly(c, empty=empty)
    if shell:
        from glove_shell import mount

        mount(xml, shell)
    if split_palm:
        fixed_branches(xml)
    m = mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
    assert not (m.neq or m.nsensor) and m.nu == 22 and m.nq == 22 + (0 if empty else 7)
    m.actuator_biasprm[:, 2] = native_kv()
    m.opt.impratio = c.ratio
    m.dof_frictionloss[:22] *= c.fric
    if not empty:
        np.testing.assert_allclose(m.body("gauge").mass[0], c.mass, atol=1e-8)
    return m


@lru_cache(maxsize=16)
def lookup(design, system="slide"):
    if system != "slide":
        from glove_profile import fixed_law

        return fixed_law(
            design if design in ("free", "full") else "center",
            system,
            side=design != "leaf",
            leaves=design != "side",
        )
    spec = curves(
        design if design in ("free", "full") else "center",
        side=design != "leaf",
        leaves=design != "side",
    )
    return spec


def bias(c):
    if c.design in ("stock", "mass_only"):
        return None
    return Glove(
        lookup(c.design, c.system), elastic=c.scale, drag=c.drag, viscous=c.damp
    )


class Survey:
    def __init__(self, m):
        self.labels = np.full(m.ngeom, 6, int)
        item = m.body("gauge").id
        self.obj = m.geom_bodyid == item
        self.tmp = np.zeros(6)
        for i, b in enumerate(m.geom_bodyid):
            name = m.body(b).name
            if name.startswith("right_"):
                tag = name.split("_")[1]
                self.labels[i] = 0 if tag == "hand" else LABELS.index(tag)

    def contacts(self, m, d):
        force = np.zeros(7)
        for i in range(d.ncon):
            a, b = d.contact[i].geom
            if self.obj[a] or self.obj[b]:
                mj.mj_contactForce(m, d, i, self.tmp)
                force[self.labels[b if self.obj[a] else a]] += self.tmp[0]
        return force


def reference(t, stop, release, c):
    if t >= stop:
        return release + (OPEN_GAUGE - release) * ramp(t - stop, RETURN)
    if t < 700:
        return OPEN_GAUGE + (CLOSED - OPEN_GAUGE) * ramp(t, 700)
    # One slow, contact-free index independence check before the steady load.
    if c.finger and 1350 <= t <= 2250:
        u = CLOSED.copy()
        u[5:9] += np.array([-0.10, -0.14, -0.04, -0.025]) * (
            0.5 - 0.5 * np.cos(2 * np.pi * (t - 1350) / 900)
        )
        return u
    return CLOSED


def run(c, *, law=None, model=None):
    m = scene(c) if model is None else model
    d = mj.MjData(m)
    d.qpos[:22] = OPEN_GAUGE
    d.ctrl[:] = OPEN_GAUGE
    if c.roll:
        d.qpos[25:29] = [np.cos(c.roll / 2), 0.0, np.sin(c.roll / 2), 0.0]
    mj.mj_forward(m, d)
    init_depth = -1000 * d.contact.dist.min(initial=0.0)
    if init_depth > 0.01:
        reasons = [
            (
                m.body(m.geom_bodyid[a]).name,
                m.body(m.geom_bodyid[b]).name,
                round(d.contact[i].dist * 1000, 3),
            )
            for i, (a, b) in enumerate(d.contact.geom)
            if d.contact[i].dist < -0.00001
        ]
        raise ValueError(("Initial overlap", reasons))
    start = LATER
    stop = start + int(c.duration * 1000)
    n = stop + RETURN + 500
    kp = m.actuator_gainprm[:, 0]
    assist = bias(c) if law is None else law
    sensors = Survey(m)
    q = np.zeros((n + 1, m.nq))
    q[0] = d.qpos
    v = np.zeros((n, 22))
    u = np.zeros_like(v)
    tau = np.zeros_like(v)
    passive = np.zeros_like(v)
    accel = np.zeros_like(v)
    depth = np.zeros(n)
    load = np.zeros((n, 7))
    table = np.zeros(n)
    com = np.zeros((n, 3))
    clips = np.zeros(n, int)
    g = m.body("gauge").id
    idx = m.body("right_index_DP").id
    tip = np.zeros((n, 3))
    release = CLOSED
    old = mj.get_mjcb_passive()
    if old is not None:
        raise RuntimeError("Process already has a passive callback")
    try:
        if assist:
            mj.set_mjcb_passive(assist.passive)
        for t in range(n):
            if t == start and c.cut:
                m.opt.disableflags |= OFF
                d.ctrl[:] = 0.0
            if t == stop:
                m.opt.disableflags &= ~OFF
                if c.cut:
                    release = d.qpos[:22].copy()
            table[t] = d.mocap_pos[0, 1] = -0.072 - 0.218 * ramp(t - RAISE, 430.0)
            if t % 2 == 0 and not (c.cut and start <= t < stop):
                ref = reference(t, stop, release, c)
                raw = (
                    assist.adjust(ref, d.qpos, d.qvel, kp, c.fraction)
                    if assist
                    else ref
                )
                d.ctrl[:] = raw.clip(LOW, HIGH)
                clips[t] = np.count_nonzero(raw != d.ctrl)
            mj.mj_step(m, d)
            q[t + 1] = d.qpos
            v[t] = d.qvel[:22]
            accel[t] = d.qacc[:22]
            u[t] = d.ctrl
            tau[t] = d.qfrc_actuator[:22]
            if assist:
                passive[t] = assist.last
            load[t] = sensors.contacts(m, d)
            tip[t] = d.xipos[idx]
            depth[t] = -1000 * d.contact.dist.min(initial=0.0)
            com[t] = d.xipos[g]
    finally:
        if assist:
            mj.set_mjcb_passive(old)
    if c.cut:
        assert not tau[start:stop].any()
    assert not any(w.number for w in d.warning)
    assert not (d.qfrc_applied.any() or d.xfrc_applied.any())
    a = {
        "qpos": q,
        "qvel": v,
        "qacc": accel,
        "commands": u,
        "torque": tau,
        "passive": passive,
        "normal": load,
        "depth": depth,
        "com": com,
        "table": table,
        "index": tip,
        "clips": clips,
        "start": start,
        "stop": stop,
    }
    return report(c, m, a), a


def summarize(a, i):
    dq = np.diff(a["qpos"][:, :22], axis=0)[i]
    tau = a["torque"][i]
    rms = np.sqrt((tau**2).mean(0))
    return {
        "sum_mean_Nm2": float(rms @ rms),
        "joint_rms_Nm": rms.tolist(),
        "sum_rms_Nm": float(rms.sum()),
        "peak_Nm": float(abs(tau).max()),
        "power_proxy_Nm2s": float((tau**2).sum() * 0.001),
        "positive_work_J": float(np.maximum(tau * dq, 0.0).sum()),
        "abs_work_J": float(np.abs(tau * dq).sum()),
    }


def rotation_error(x, ref):
    return np.rad2deg(2 * np.arccos(np.clip(abs(x @ ref), 0.0, 1.0)))


def report(c, m, a):
    t, u = a["start"], a["stop"]
    sl = slice(t, u)
    q = a["qpos"]
    travel = 1000.0 * np.linalg.norm(q[T0 : u + 1, 22:25] - q[T0, 22:25], axis=1)
    turn = rotation_error(q[T0 : u + 1, 25:], q[T0, 25:])
    lead = 1000.0 * np.linalg.norm(q[t, 22:25] - q[0, 22:25])
    yaw = rotation_error(q[t : t + 1, 25:], q[0, 25:])[0]
    forces = a["normal"][T0:u]
    err = np.abs(q[t:u, :22] - q[t, :22])
    transfer = 1000.0 * np.linalg.norm(a["index"][1350:2250] - a["index"][1350], axis=1)
    vratio = np.abs(a["qvel"]) / SPEED
    names = [m.joint(i).name for i in range(22)]
    periods = [(0, t), (u, len(a["torque"]))] + ([] if c.cut else [(t, u)])
    violations = sum(
        check_commands(names, a["commands"][i:j], q[i : j + 1]) for i, j in periods
    )
    held = (travel <= 10.0) & (turn <= 10.0)
    loss = np.flatnonzero(~held)
    free = forces[:, 6].max() < 0.001
    pos_all = 1000.0 * np.linalg.norm(q[T0 : u + 1, 22:25] - q[0, 22:25], axis=1)
    angle_all = rotation_error(q[T0 : u + 1, 25:], q[0, 25:])
    return {
        "trial": vars(c),
        "duration_s": (u - t) * 0.001,
        "weight_g": m.body("gauge").mass[0] * 1000.0,
        "added_g": masses(c.index, c.system)["grams"] if c.design != "stock" else 0.0,
        "com_mm": (1000.0 * m.body("gauge").ipos).tolist(),
        "start_shift_mm": float(lead),
        "start_deg": float(yaw),
        "steady_held": bool(held.all() and free),
        "aligned": bool(lead < 12.0 and yaw < 12.0),
        "held": bool(held.all() and lead < 12.0 and yaw < 12.0 and free),
        "support_free": bool(free),
        "exit_s": None if not len(loss) else float((loss[0] + T0 - t) * 0.001),
        "drift_mm": float(travel.max()),
        "rotation_deg": float(turn.max()),
        "total_mm": float(pos_all.max()),
        "total_deg": float(angle_all.max()),
        "max_joint_drift_deg": float(np.rad2deg(err.max())),
        "mean_hand_deg": np.rad2deg(q[sl, :22].mean(0)).tolist(),
        "index_excursion_mm": float(transfer.max()),
        "index_peak_N": float(a["normal"][1350:u, 2].max()),
        "normal_N": dict(zip(LABELS, a["normal"][sl].mean(0).tolist())),
        "grip_N": float(a["normal"][sl, :6].sum(1).mean()),
        "close": summarize(a, slice(0, 1350)),
        "finger": summarize(a, slice(1350, 2250)),
        "hold": summarize(a, sl),
        "open": summarize(a, slice(u, u + RETURN)),
        "idle": summarize(a, slice(-200, None)),
        "all": summarize(a, slice(None)),
        "depth_mm": float(a["depth"][:u].max()),
        "peak_speed_ratio": float(vratio[:u].max()),
        "post_peak_ratio": float(vratio[u:].max()),
        "clips": int(a["clips"].sum()),
        "command_violations": violations,
        "peak_cut_Nm": float(abs(a["torque"][sl]).max()) if c.cut else None,
        "released": bool((q[-1, 23] < -0.055) and a["normal"][-10:, :6].max() < 0.01),
    }
