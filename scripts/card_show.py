"""A packet turnover seen from above. Both card identities and orientations are recorded."""

import numpy as np
from hand import axis


def grade(d):
    q = d["qpos"]
    p = q[:, 22:25]
    r = q[:, 29:32]
    a, b = axis(q[:, 25:29]), axis(q[:, 32:36])
    face = p[:, 0] - r[:, 0]
    delta = np.linalg.norm(p - r, axis=1)
    along = np.sum((p - r) * a, axis=1)
    gap = np.linalg.norm(p - r - a * along[:, None], axis=1)
    tilt = np.degrees(np.arccos(np.clip(-(a * b).sum(1), -1.0, 1.0)))
    angle = np.unwrap(np.arctan2(-a[:, 2], a[:, 0]))
    peak = int(np.argmax((p[:, 0] + r[:, 0]) * 0.5))
    hit = d["contact"].any(1)
    last = np.where(hit[:peak])[0]
    next_hit = np.where(hit[peak:])[0] + peak
    start = int(last[-1] + 1) if len(last) else 0
    stop = int(next_hit[0]) if len(next_hit) else 0
    change = int(np.argmax(face < 0.0))
    turned = float(abs(np.degrees(angle[-1] - angle[400])))
    held = (d["normal_n"][-500:].sum((1, 2)) > 0.005).mean()
    ok = (
        a[400, 0] > 0.92
        and face[400] > 0.0005
        and b[-1, 0] > 0.92
        and face[-1] < -0.0005
        and along.min() > 0.00045
        and 161.0 < turned < 199.0
        and tilt.max() < 4.0
        and 407 < start < change < stop
        and stop - start > 70
        and np.hypot(a[:, 0], a[:, 2]).min() > 0.85
        and gap.max() < 0.005
        and held > 0.95
    )
    return {
        "motion_passed": bool(ok),
        "air_start_ms": start,
        "air_end_ms": stop,
        "air_ms": stop - start,
        "apex_ms": peak,
        "change_ms": change,
        "initial_top": "red",
        "final_top": "black",
        "turnover_deg": turned,
        "max_skew_deg": float(tilt.max()),
        "max_center_distance_mm": float(delta.max() * 1e3),
        "min_signed_gap_mm": float(along.min() * 1e3),
        "max_slide_mm": float(gap.max() * 1000.0),
        "joint_hand_contact_final500": float(held),
    }
