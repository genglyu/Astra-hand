"""Repeat the nominal trials with four passive side sensors and size a camera."""

import json
from collections import defaultdict

import mujoco as mj
import numpy as np
from demo import OUT, charge, flip, simulate
from hand import DT, PADS, axis, model

# Illustrative camera geometry at the working distance, not a calibrated camera.
WIDTH_MM = 320.0
WIDTH_PX = 1280


def camera(v):
    speed = float(np.max(v))
    return {
        "fov_width_mm": WIDTH_MM,
        "pixels": WIDTH_PX,
        "peak_endpoint_m_s": speed,
        "p99_endpoint_m_s": float(np.percentile(v, 99)),
        "exposure_us_for_one_pixel": WIDTH_MM * 1000 / (WIDTH_PX * speed),
        "motion_mm_per_frame": {
            str(hz): speed * 1000 / hz for hz in (60, 120, 240, 500)
        },
    }


def summary(active):
    starts = np.flatnonzero(np.diff(np.r_[False, ~active, False].astype(int)) == 1)
    ends = np.flatnonzero(np.diff(np.r_[False, ~active, False].astype(int)) == -1)
    if not len(starts):
        return None
    j = (ends - starts).argmax()
    return {
        "start_ms": int(starts[j]),
        "end_ms": int(ends[j]),
        "duration_ms": int(ends[j] - starts[j]),
    }


def stats(g):
    return {
        "active_ms": int(np.count_nonzero(g > 0)),
        "above_0_2N_ms": int(np.count_nonzero(g >= 0.2)),
        "p50_p95_peak_active_N": np.percentile(g[g > 0], [50, 95, 100]).tolist()
        if (g > 0).any()
        else [0] * 3,
    }


def instrument(name, hand, plain):
    d = mj.MjData(hand)
    ctrl, _settle = (charge if name == "charge" else flip)(hand, d)
    ref = simulate(name, plain)[1]
    gid = hand.geom("barrel").id
    radius, half = hand.geom("barrel").size[:2]
    forces = np.zeros((len(ctrl), len(PADS)))
    active = np.zeros(len(ctrl), bool)
    tips = np.zeros(len(ctrl), bool)
    patches = defaultdict(list)
    wrench = np.zeros(6)
    for i, u in enumerate(ctrl):
        d.ctrl[:] = u
        mj.mj_step(hand, d)
        forces[i] = d.sensordata
        for ic, c in enumerate(d.contact):
            if gid not in c.geom or c.efc_address < 0:
                continue
            other = c.geom2 if c.geom1 == gid else c.geom1
            body = hand.geom_bodyid[other]
            pt = d.xmat[body].reshape(3, 3).T @ (c.pos - d.xpos[body])
            mj.mj_contactForce(hand, d, ic, wrench)
            geom = hand.geom(other).name
            patches[geom].append((i, wrench[0], *list(pt * 1000)))
            active[i] = True
            tips[i] |= "elastomer" in geom
        if not np.allclose(ref["qpos"][i + 1], d.qpos, atol=1e-11, rtol=0):
            raise ValueError("A passive sensor altered the trajectory")
    q = ref["qpos"]
    p = q[:, 22:25]
    a = axis(q[:, 25:29])
    ends = np.stack([p + j * (radius + half) * a for j in [-1, 1]], axis=1)
    v = np.linalg.norm(np.diff(ends, axis=0) / DT, axis=-1).max(1)
    touch = {}
    for geom, items in sorted(patches.items()):
        pts = np.array(items)
        g = np.bincount(pts[:, 0].astype(int), weights=pts[:, 1], minlength=len(ctrl))
        touch[geom] = dict(
            link=hand.body(hand.geom(geom).bodyid[0]).name,
            contact_steps=len(np.unique(pts[:, 0])),
            centroid_link_mm=pts[:, 2:].mean(0).tolist(),
            extent_min_max_link_mm=[
                pts[:, 2:].min(0).tolist(),
                pts[:, 2:].max(0).tolist(),
            ],
            **stats(g),
        )
    rows = {
        "gravity_m_s2": hand.opt.gravity.tolist(),
        "duration_ms": len(ctrl),
        "camera": camera(v),
        "tip_elastomer_contact_ms": int(tips.sum()),
        "longest_no_pen_hand_contact": summary(active),
        "contact_geoms": touch,
        "side_pads": {
            name: dict(center_mm=pos, half_size_mm=size, **stats(f))
            for (name, (pos, size)), f in zip(PADS.items(), forces.T)
        },
    }
    if name == "flip":
        dv = ref["qvel"][419, 22:25] - ref["qvel"][219, 22:25]
        assert not active[220:420].any()
        rows["measured_free_flight_220_to_420ms_m_s2"] = (dv / 0.2).tolist()
    data = np.column_stack(
        (
            np.arange(1, len(ctrl) + 1),
            v,
            ref["turns"][1:],
            active,
            tips,
            forces,
            ends[1:].reshape(len(ctrl), 6) * 1e3,
        )
    )
    np.savetxt(
        OUT / f"{name}_sensors.csv",
        data,
        delimiter=",",
        fmt="%.9g",
        comments="",
        header="time_ms,endpoint_speed_m_s,turns,hand_contact,tip_contact,"
        + ",".join(link + "_N" for link in PADS)
        + ",Ax_mm,Ay_mm,Az_mm,Bx_mm,By_mm,Bz_mm",
    )
    return rows


def main():
    OUT.mkdir(exist_ok=True)
    hand = model(True)
    plain = model()
    report = {}
    for name in ("charge", "flip"):
        row = instrument(name, hand, plain)
        report[name] = row
        print(
            name,
            row["camera"],
            row["longest_no_pen_hand_contact"],
            row["tip_elastomer_contact_ms"],
        )
    (OUT / "sensors.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
