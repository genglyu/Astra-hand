"""Fixed-eye Snap Change. Validate visibility by projecting the complete hidden solid."""

import argparse
import json
from pathlib import Path

import numpy as np
from poker import OUT
from poker_eval import coverage
from poker_robust import CONTROL, read
from snap_play import material, play
from snap_visibility import TARGET
from trick_eval import gap


def occlusion(q, eye, size):
    # Black paper has R3.4 corners and a small bevel. Require the projection of the
    # entire red bounding box to fit inside a slightly more conservative outline.
    ext = np.array([size[0], size[1], size[2] + 0.014])
    margin, depth, _uv = coverage(q, eye, ext)
    radius = 3.6
    dx = radius - margin
    signed = radius - (
        np.linalg.norm(np.maximum(dx, 0.0), axis=-1) + np.minimum(dx.max(-1), 0.0)
    )
    return signed.min(-1), depth.min(-1)


def relief(a, q):
    """Fixed eye displacements in the plane perpendicular to the nominal viewing direction."""
    focus = (a["c"] + a["R"] @ TARGET) * 0.001
    axis = a["eye"] - focus
    distance = np.linalg.norm(axis)
    ez = axis / distance
    ex = np.cross(a["R"][:, 1], ez)
    ex /= np.linalg.norm(ex)
    ey = np.cross(ez, ex)
    offsets = np.arange(-100, 101, 5)
    x, y = np.meshgrid(offsets, offsets)
    eyes = a["eye"] + 0.001 * (x.ravel()[:, None] * ex + y.ravel()[:, None] * ey)
    margins = []
    for j in range(0, len(eyes), 100):
        edge, _depth = occlusion(q[None], eyes[j : j + 100, None], a["size"])
        margins.append(edge.min(1))
    v = np.concatenate(margins).reshape(x.shape)
    xy = np.maximum(np.abs(x), np.abs(y))
    window = 0
    for radius in offsets[offsets >= 0]:
        if not (v[xy <= radius] > 0.0).all():
            break
        window = int(radius)
    return (
        offsets,
        v,
        {
            "distance_mm": float(distance * 1000.0),
            "window_halfwidth_mm": window,
            "horizontal_or_vertical_deg": float(
                np.degrees(np.arctan2(window, distance * 1000.0))
            ),
            "grid_mm": 5,
            "grid_window_mm": 100,
            "sample_ms": 5,
        },
    )


def verify(a, m=None, observe=True):
    if m is None:
        m = material(a)
    r, d = play(a, observe=observe, m=m)
    step = round(0.001 / m.opt.timestep)
    q = d["substep_q"]
    hidden, depth = occlusion(q, a["eye"], a["size"])
    danger = np.flatnonzero((hidden <= 0.0) | (depth < 0.0))
    sealed = (int(danger[-1]) + 1) / step if len(danger) else 0.0
    start = 650 * step
    last = slice(-500 * step, None)
    margin = float(hidden[start:].min())
    back = float(depth[start:].min())
    angles = d["separation_deg"][last]
    continuous = margin > 0 and back >= 0
    normals = d["normal_n"]
    contact = normals[:, :, :6].sum(2)
    touch = contact > 0.005
    t = slice(280 * step, 650 * step)
    stats = {
        "fully_behind_from_ms": sealed if sealed <= r["duration_ms"] else None,
        "min_outline_margin_from_650_ms_mm": margin,
        "min_depth_from_650_ms_mm": back,
        "margin_last500_mm": float(hidden[last].min()),
        "depth_last500_mm": float(depth[last].min()),
        "min_separation_last500_deg": float(angles.min()),
        "max_separation_last500_deg": float(angles.max()),
        "longest_without_finger_ms": [gap(touch[t, k]) / step for k in range(2)],
        "finger_contact_during_change_pct": (100 * touch[t].mean(0)).tolist(),
        "hold_mean_contact_force_n": normals[last, :, :6].mean(0).tolist(),
        "strict_coverage": bool(continuous),
        "physical_hold": bool(r["motion_passed"]),
    }
    ok = (
        r["motion_passed"]
        and r["max_card_sat_overlap_mm"] < 0.24
        and angles.min() > 80.0
        and angles.max() < 105.0
        and max(r["max_overlap_mm"]) < 0.5
    )
    r.update(stats)
    r["pinch_passed"] = bool(ok)
    r["passed"] = bool(ok and continuous)
    d.update(full_margin_mm=hidden, back_clearance_mm=depth)
    if observe and r["motion_passed"]:
        audience = r["audience"]
        r["passed"] = bool(
            r["passed"]
            and audience["new_visible_pct"] > 82.0
            and audience["wrong_before_pct"] < 2.0
            and 0 < audience["transition_ms"] < 150
            and audience["old_including_edge_vs_new_after_pct"] == 0.0
        )
        offsets, grid, r["sightline"] = relief(a, q[start :: 5 * step])
        d.update(offset_mm=offsets, view_margin_mm=grid)
    return r, d


def generate(path=CONTROL, save=True):
    a = read(path)
    r, d = verify(a)
    print(json.dumps(r, indent=2))
    if save:
        if not r["passed"]:
            raise RuntimeError("Snap Change did not stay completely concealed")
        OUT.mkdir(exist_ok=True, parents=True)
        np.savez_compressed(OUT / "poker.npz", **a, **d)
        (OUT / "poker.json").write_text(json.dumps(r, indent=2) + "\n")
    return r


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, default=CONTROL)
    p.add_argument("--inspect", action="store_true")
    o = p.parse_args()
    generate(o.source, not o.inspect)
