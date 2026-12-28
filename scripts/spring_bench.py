"""Gravity-loaded free cylinder, powered release, power cut and empty closure tests."""

import argparse
import json
from functools import lru_cache
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from demo import check_commands
from fruit import base
from hand import wave_xml
from pen_lab import compact
from spin import HIGH, LOW, SPEED
from spring_control import Compensator
from spring_hand import OUT, build, install, read, spring_ratio

FE = np.array([5, 9, 13, 18])
FLEX = np.sort(np.r_[FE, FE + 2, FE + 3])
OPEN = np.array(
    [
        1.30,
        -0.28,
        0.13,
        -0.10,
        0.30,
        0.30,
        -0.06,
        0.56,
        0.37,
        0.30,
        0.0,
        0.56,
        0.37,
        0.30,
        0.04,
        0.56,
        0.37,
        0.04,
        0.30,
        0.13,
        0.56,
        0.37,
    ]
)
GRIP = np.array(
    [
        1.50,
        -0.15,
        0.58,
        -0.10,
        0.89,
        1.08,
        -0.025,
        1.32,
        0.89,
        1.08,
        0.0,
        1.32,
        0.89,
        1.08,
        0.02,
        1.32,
        0.89,
        0.065,
        1.18,
        0.095,
        1.32,
        0.89,
    ]
)
GENTLE = 0.72 * base + 0.28 * GRIP
CUT = 1500
RETURN = 700
OFF = int(mj.mjtDisableBit.mjDSBL_ACTUATION)
DIGITS = ["hand", "thumb", "index", "middle", "ring", "pinky"]


@lru_cache(maxsize=8)
def profile(gain):
    if not gain:
        return {}
    if not (OUT / "right.urdf").exists():
        build()
    spec = read(OUT / "right.urdf")
    for name, v in spec.items():
        v["stiffness"] *= spring_ratio(name, gain)
        v["added_damping"] *= spring_ratio(name, gain)
    return spec


def scene(
    gain=0.0,
    mass=0.18,
    radius=0.024,
    mu=0.68,
    *,
    visual=False,
    empty=False,
    fixture=False,
):
    root = wave_xml()
    if not visual:
        compact(root)
    root.find("option").set("gravity", "0 -9.81 0")
    install(root, profile(gain))
    world = root.find("worldbody")
    if not empty:
        item = ET.SubElement(
            world, "body", name="item", pos=".056 0 .090", quat="1 1 0 0"
        )
        if not fixture:
            ET.SubElement(item, "freejoint", name="free_item")
        ET.SubElement(
            item,
            "geom",
            name="cylinder",
            type="cylinder",
            size=f"{radius} .085",
            mass=str(mass),
            priority="1",
            condim="4",
            friction=f"{mu} .001 .0002",
            solref=".004 1",
            rgba=".08 .53 .57 1",
        )
        if not fixture:
            # Catch objects which roll off the lowered support, out of hand reach.
            ET.SubElement(
                world,
                "geom",
                name="floor",
                type="plane",
                size=".6 .6 .01",
                pos="0 -.27 0",
                quat="1 -1 0 0",
                rgba=".2 .25 .30 1",
            )
            table = ET.SubElement(
                world, "body", name="table", mocap="true", pos=".056 -.091 .09"
            )
            ET.SubElement(
                table,
                "geom",
                name="support",
                type="box",
                size=".12 .006 .12",
                friction=".75 .0008 .0001",
                condim="4",
                priority="2",
                solref=".003 1",
                rgba=".29 .34 .38 1",
            )
    m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    assert not (m.neq or m.nsensor) and m.nu == 22
    return m


def servo(m, spec):
    names = [m.joint(i).name for i in range(22)]
    kp = m.actuator_gainprm[:22, 0]
    assert np.array_equal(m.actuator_trnid[:22, 0], np.arange(22))
    assert np.allclose(m.actuator_biasprm[:22, 1], -kp)
    return Compensator(names, spec, kp, LOW, HIGH)


def groups(m):
    labels = np.full(m.ngeom, -1, int)
    for i in range(m.ngeom):
        name = m.body(m.geom_bodyid[i]).name
        if name.startswith("right_"):
            labels[i] = DIGITS.index(name.split("_")[1])
    return labels


def loads(m, d, obj, labels):
    normal = np.zeros(7)
    wrench = np.empty(6)
    for j in range(d.ncon):
        con = d.contact[j]
        if con.efc_address < 0 or obj not in con.geom:
            continue
        mj.mj_contactForce(m, d, j, wrench)
        normal[labels[con.geom1 + con.geom2 - obj]] += wrench[0]
    return normal


def ramp(t, duration):
    return 0.5 - 0.5 * np.cos(np.pi * min(max(t / duration, 0.0), 1.0))


def effort(data, sl):
    tau = data["torques"][sl]
    dq = np.diff(data["qpos"][:, :22], axis=0)[sl]
    mean = np.square(tau).mean(0)
    return {
        "sum_mean_tau2_Nm2": float(mean.sum()),
        "integral_tau2_Nm2s": float(np.square(tau).sum() * 0.001),
        "positive_work_J": float(np.maximum(tau * dq, 0.0).sum()),
        "absolute_work_J": float(abs(tau * dq).sum()),
        "RMS_per_joint_Nm": np.sqrt(mean).tolist(),
        "peak_Nm": float(abs(tau).max()),
    }


def run(
    gain=0.0,
    fraction=0.0,
    *,
    seconds=10.0,
    mass=0.18,
    radius=0.024,
    mu=0.68,
    cut=False,
    relaxed_hold=False,
    light=False,
    fixture=False,
):
    """Lower the starting table. No pose injection or external load on the payload."""
    m = scene(gain, mass, radius, mu, fixture=fixture)
    d = mj.MjData(m)
    d.qpos[:22] = OPEN
    d.ctrl[:] = OPEN
    mj.mj_forward(m, d)
    assert d.contact.dist.min(initial=0.0) >= -1.0e-8
    control = servo(m, profile(gain))
    labels = groups(m)
    obj = m.geom("cylinder").id
    goal = GENTLE if light else GRIP
    end = CUT + round(seconds * 1000)
    assert end % 2 == 0 and end > CUT + 600
    n = end + RETURN + 550
    q = np.empty((n + 1, m.nq))
    q[0] = d.qpos
    v = np.empty((n, 22))
    tau = np.empty((n, 22))
    u = np.empty((n, 22))
    passive = np.empty((n, 22))
    depth = np.empty(n)
    normal = np.zeros(((n + 9) // 10, 7))
    clipped = 0
    release = goal
    for t in range(n):
        if t == CUT and cut:
            m.opt.disableflags |= OFF
        if t == end:
            m.opt.disableflags &= ~OFF
            if cut or relaxed_hold:
                release = d.qpos[:22].copy()
        if not fixture:
            # The table moves away after closing. It cannot follow the item.
            d.mocap_pos[0, 1] = -0.091 - 0.16 * min(1.0, max(0.0, (t - 850) / 450.0))
        if not t % 2:
            nominal = (
                OPEN + (goal - OPEN) * ramp(t, 620)
                if t < end
                else release + (OPEN - release) * ramp(t - end, RETURN)
            )
            if cut and CUT <= t < end:
                d.ctrl[:] = 0.0  # actuation is disabled as well
            else:
                mix = ramp(t - CUT, 350) if relaxed_hold and t < end else 0.0
                # Reduce drive stiffness and let the springs provide most of the holding load.
                if mix:
                    nominal = d.qpos[:22] + (1.0 - 0.9 * mix) * (nominal - d.qpos[:22])
                d.ctrl[:], links = control.adjust(
                    nominal, d.qpos[:22], d.qvel[:22], fraction * (1 - mix)
                )
                clipped += links
        mj.mj_step(m, d)
        if not t % 10:
            normal[t // 10] = loads(m, d, obj, labels)
        depth[t] = -1000 * d.contact.dist.min(initial=0.0)
        q[t + 1] = d.qpos
        v[t] = d.qvel[:22]
        u[t] = d.ctrl
        tau[t] = d.qfrc_actuator[:22]
        passive[t] = d.qfrc_spring[:22]
    assert not any(w.number for w in d.warning)
    assert not (np.any(d.qfrc_applied) or np.any(d.xfrc_applied))
    data = {
        "qpos": q,
        "qvel": v,
        "commands": u,
        "torques": tau,
        "spring": passive,
        "normals_100Hz": normal,
        "depth_mm": depth,
        "release_ms": end,
    }
    if cut:
        assert abs(tau[CUT:end]).max() == 0.0
    steady = slice(CUT + 500, end)
    sit = normal[(CUT + 500) // 10 : end // 10]
    names = [m.joint(i).name for i in range(22)]
    violations = check_commands(names, u[:CUT], q[: CUT + 1])
    if not cut:
        violations += check_commands(names, u[CUT:end], q[CUT : end + 1])
    violations += check_commands(names, u[end:], q[end:])
    stats = {
        "gain": gain,
        "fraction": fraction,
        "hold_s": seconds,
        "mass_kg": mass,
        "radius_mm": radius * 1000,
        "mu": mu,
        "power_cut": cut,
        "gentle": light,
        "relaxed_hold": relaxed_hold,
        "fixture": fixture,
        "peak_speed_ratio": float((abs(v) / SPEED).max()),
        "peak_penetration_mm": float(depth.max()),
        "peak_before_release_mm": float(depth[:end].max()),
        "saturation_count": int(clipped),
        "command_violations": violations,
        "contact_by_group_N": dict(
            zip(DIGITS, sit[:, :6].mean(0).tolist(), strict=True)
        ),
        "mean_normal_N": float(sit[:, :6].sum(1).mean()),
        "p5_normal_N": float(np.percentile(sit[:, :6].sum(1), 5)),
        "p95_normal_N": float(np.percentile(sit[:, :6].sum(1), 95)),
        "close": effort(data, slice(0, CUT)),
        "steady": effort(data, steady),
        "open": effort(data, slice(end, end + RETURN)),
        "open_idle": effort(data, slice(-320, None)),
        "opening_storage_change_J": float(
            control.stored(q[end + RETURN, :22]) - control.stored(q[end, :22])
        ),
        "cut_torque_peak_Nm": float(abs(tau[CUT:end]).max()) if cut else None,
        "cycle_tau2_Nm2s": float(np.square(tau).sum() * 0.001),
    }
    if not fixture:
        pos = q[CUT : end + 1, 22:25] * 1000.0
        drop = pos[0, 1] - pos[:, 1]
        drift = np.linalg.norm(pos - pos[:1], axis=1)
        held = (drift < 10.0) & (pos[:, 1] > -40.0)
        loss = np.flatnonzero(~held)
        tdrop = np.flatnonzero(drop > 50.0)
        stats.update(
            held=bool(held.all() and sit[:, 6].max() < 0.001),
            exit_10mm_s=None if not len(loss) else float(loss[0] * 0.001),
            fall_50mm_s=None if not len(tdrop) else float(tdrop[0] * 0.001),
            max_drift_mm=float(drift.max()),
            down_mm=float(drop[-1]),
            drift_at_2s_mm=float(drift[min(len(drift) - 1, 2000)]),
            table_peak_during_hold_N=float(normal[CUT // 10 : end // 10, 6].max()),
            released=None
            if len(tdrop)
            else bool(q[-1, 23] < -0.065 and normal[-10:, :6].sum() < 0.05),
        )
    return stats, data


def unpowered(gain=0.0, seconds=5.0):
    m = scene(gain, empty=True)
    m.opt.disableflags |= OFF
    d = mj.MjData(m)
    d.qpos[:] = OPEN
    q = [d.qpos.copy()]
    peak, depth = 0.0, 0.0
    for _ in range(int(1000 * seconds)):
        mj.mj_step(m, d)
        q.append(d.qpos.copy())
        peak = max(peak, float((abs(d.qvel) / SPEED).max()))
        depth = max(depth, float(-1000 * d.contact.dist.min(initial=0.0)))
        assert not d.qfrc_actuator.any()
    q = np.stack(q)
    return {
        "gain": gain,
        "seconds": seconds,
        "final_rad": q[-1].tolist(),
        "mean_flexion_deg": np.rad2deg(q[-1, FLEX].reshape(4, 3).mean(0)).tolist(),
        "degree_change": float(np.rad2deg((q[-1, FLEX] - q[0, FLEX]).mean())),
        "peak_speed_ratio": peak,
        "penetration_mm": depth,
    }, q


def sweep(seconds=30.0, save=True):
    rows = {}
    configurations = {
        "original": {},
        "assisted": {"gain": 1.0, "fraction": 1.0},
        "weak": {"gain": 0.35, "fraction": 1.0},
        "weak_off": {"gain": 0.35, "fraction": 1.0, "cut": True},
        "unchanged": {"gain": 1.0},
        "original_off": {"cut": True},
        "assisted_off": {"gain": 1.0, "fraction": 1.0, "cut": True},
        "stronger_off": {"gain": 1.5, "fraction": 1.0, "cut": True},
        "original_relaxed": {"relaxed_hold": True},
        "assisted_relaxed": {"gain": 1.0, "fraction": 1.0, "relaxed_hold": True},
        "light": {"light": True},
        "light_assisted": {"gain": 1.0, "fraction": 1.0, "light": True},
        "fixture": {"fixture": True},
        "fixture_spring": {"gain": 1.0, "fixture": True},
        "fixture_comp": {"gain": 1.0, "fraction": 1.0, "fixture": True},
    }
    for name, settings in configurations.items():
        st, data = run(
            seconds=seconds if not settings.get("fixture") else 4.0, **settings
        )
        rows[name] = st
        if save:
            np.savez_compressed(OUT / (name + ".npz"), **data)
        print(
            name,
            st.get("held"),
            st.get("released"),
            "force",
            round(st["mean_normal_N"], 3),
            "torque2",
            round(st["steady"]["sum_mean_tau2_Nm2"], 4),
            "drift",
            round(st.get("max_drift_mm", 0.0), 3),
            "depth,v,limits",
            round(st["peak_penetration_mm"], 3),
            round(st["peak_speed_ratio"], 3),
            st["command_violations"],
            flush=True,
        )
    for gain, name in [(0.0, "relaxed"), (0.35, "weak_closed"), (1.0, "closed")]:
        rows[name], q = unpowered(gain)
        if save:
            np.savez_compressed(OUT / (name + ".npz"), qpos=q)
    if save:
        (OUT / "bench.json").write_text(
            json.dumps(rows, indent=2, allow_nan=False) + "\n"
        )
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--test", action="store_true")
    args = ap.parse_args()
    sweep(args.seconds, not args.test)
