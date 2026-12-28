"""One-sided *impossibility* test for stationary horizontal pens.

Shifting a hinge anchor along its axis leaves both attached rigid links
unchanged. The triangle inequality bounds the distance from a shoulder
anchor to every contact vertex, even if all angle limits are relaxed.
The shifted shoulder follows a circle under the fixed-base T800 waist yaw.
A positive gap rules out contact. A nonpositive gap proves nothing.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import mujoco as mj
import numpy as np
from pen_protocol import dump
from pick_shape import finger_mesh
from pick_world import OUT, build
from table_vision import DECK

# Distances in m. These simply choose points on the hinge lines. The signs
# of the shoulder and elbow pitch axes are mirrored across the two arms.
ANCHORS = np.array([-0.030, 0.0, -0.049, 0.002, -0.139])
MIRROR = np.array([-1.0, 1.0, 1.0, -1.0, 1.0])


def bounds(m):
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    waist = m.body("LINK_WAIST_YAW").id
    joint = m.body_jntadr[waist]
    np.testing.assert_allclose(d.xaxis[joint], [0, 0, 1], atol=1e-10)
    np.testing.assert_allclose(d.xanchor[joint, :2], 0.0, atol=1e-10)
    prop = m.geom("barrel")
    assert prop.type[0] == mj.mjtGeom.mjGEOM_CAPSULE
    np.testing.assert_allclose(prop.size[:2], [0.006, 0.065], atol=1.0e-10)
    rows = []
    for bid in range(1, m.nbody):
        chain = []
        torso = bid
        while torso not in (0, waist):
            if m.body_jntnum[torso]:
                assert m.body_jntnum[torso] == 1
                chain.append(int(m.body_jntadr[torso]))
            torso = m.body_parentid[torso]
        if not chain or torso != waist:
            continue
        js = np.array(chain[::-1])
        shoulder = m.body(m.jnt_bodyid[js[0]]).name
        if not shoulder.startswith("LINK_SHOULDER_PITCH_"):
            continue
        which = shoulder[-1]
        assert (m.jnt_type[js] == mj.mjtJoint.mjJNT_HINGE).all()
        shift = np.zeros(len(js))
        shift[:5] = (ANCHORS * (MIRROR if which == "L" else 1.0))[: len(js)]
        pivots = d.xanchor[js] + shift[:, None] * d.xaxis[js]
        path = np.linalg.norm(np.diff(pivots, axis=0), axis=1).sum()
        radius = np.linalg.norm(pivots[0, :2])
        z = pivots[0, 2]
        for i in np.flatnonzero(m.geom_bodyid == bid):
            g = m.geom(i)
            if not (
                (g.contype[0] & prop.conaffinity[0])
                or (g.conaffinity[0] & prop.contype[0])
            ):
                continue
            if m.geom_type[i] == mj.mjtGeom.mjGEOM_MESH:
                vertices = finger_mesh(m, d, i)
                distal = np.linalg.norm(vertices - pivots[-1], axis=1).max()
            else:
                distal = np.linalg.norm(d.geom_xpos[i] - pivots[-1]) + m.geom_rbound[i]
            # Margins only make the impossibility test stricter. Allow an
            # extra 0.01 mm for numerical round-off in the exported meshes.
            length = (
                path
                + distal
                + max(0.0, m.geom_margin[i])
                + max(0.0, m.geom_margin[prop.id])
                + 1e-5
            )
            rows.append(
                (
                    which,
                    m.body(bid).name,
                    int(i),
                    float(radius),
                    float(z),
                    float(length),
                )
            )
    assert {r[0] for r in rows} == {"L", "R"}
    return rows


def gap(c, rows, *, height=0.013):
    center = np.array(c["xy"])
    axis = np.array([np.cos(c["yaw"]), np.sin(c["yaw"])])
    along = np.clip(center @ axis, -0.065, 0.065)
    distance = np.linalg.norm(center - axis * along)
    # Both lower bounds are relaxed in the direction of a possible contact.
    info = []
    for hand, name, i, r, z, length in rows:
        sep = np.hypot(max(0.0, distance - r), max(0.0, z - DECK - height))
        info.append((float(sep - length - 0.006) * 1000.0, name, i))
    return min(info)


def report(folder):
    rows = bounds(build())
    data = [json.loads(t) for t in (folder / "results.jsonl").read_text().splitlines()]
    unresolved = []
    for c in data:
        if c["kind"] != "unresolved":
            continue
        rest = gap(c, rows, height=0.006)
        below = gap(c, rows)
        unresolved.append(
            {
                "group": c["group"],
                "pair": c["pair"],
                "xy": c["xy"],
                "yaw": c["yaw"],
                "gap_at_6mm": rest[0],
                "gap_below_13mm": below[0],
                "limiting_link": below[1],
                "geom": below[2],
            }
        )
    counts = Counter(r[0] for r in rows)
    result = {
        "n": len(data),
        "by_arm": dict(counts),
        "max_center_height_mm": 13.0,
        "radius_mm": 6.0,
        "half_segment_mm": 65.0,
        "anchor_shift": ANCHORS.tolist(),
        "unresolved": unresolved,
        "excluded": sum(x["gap_below_13mm"] > 0 for x in unresolved),
    }
    dump(folder / "envelope.json", result)
    # Preserve every difficult case, including the ones outside the
    # envelope. Selection is geometric and precedes any physics test.
    from pick_check import cases

    with (folder / "metrics.json").open() as f:
        protocol = json.load(f)
    available = {
        g: cases(protocol["seed"], {g: protocol[g]["n"]})
        for g in ("area", "rim", "mixed")
    }
    chosen = sorted(
        [c for c in data if c["kind"] not in ("direct", "regrip")],
        key=lambda r: (r["kind"] != "tip_roll", r["group"], r["pair"]),
    )
    sample = []
    for c in chosen:
        choice = available[c["group"]][2 * c["pair"] : 2 * c["pair"] + 2]
        for trial in choice:
            assert c["xy"] == trial["xy"] and c["yaw"] == trial["yaw"]
            sample.append(trial)
    dump(folder / "extensions.json", sample)
    print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path, nargs="?", default=OUT / "coverage")
    report(p.parse_args().folder)
