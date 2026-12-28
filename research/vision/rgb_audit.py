"""Re-read actual held-out RGB samples. Direction labels are for scoring only."""

import json
from collections import defaultdict
from time import monotonic

import numpy as np
from dataset import DESK, REPORT, read_rows
from observer import accepted
from optics import RIG
from spin_camera import VIEW, W, colors, observe, read


def variants(rgb, order):
    """Fixed sensor-space interventions and two detector-label stress tests."""
    v = read(rgb)[::order]
    yield "original", v
    for name, lo, hi in (
        ("left_half", 0, W // 2),
        ("right_half", W // 2, W),
        ("central", 176, 264),
    ):
        masked = rgb.copy()
        masked[:, lo:hi] = 95
        yield name, read(masked)[::order]
    # Remove all pixels with a ring hue. Longitudinal roll stripes use their
    # own intermediate hues, so they survive when visible on the original pen.
    stripe = rgb.copy()
    indices, _ = colors(stripe)
    stripe.reshape(-1, 3)[indices] = 95
    yield "ring_hues_removed", read(stripe)[::order]
    yield "all_labels_reversed", v[::-1]
    yield "outer_labels_exchanged", v[[5, 1, 2, 3, 4, 0]]
    three = v.copy()
    three[3:] = 0
    yield "one_color_triplet", three


def audit():
    rows = read_rows(DESK / "results.jsonl")
    stats = defaultdict(list)
    saved = []
    groups = set()
    tic = monotonic()
    for row in rows:
        case = row["case"]
        if case["pair"] != 0:
            continue
        key = f"{case['group']}_0_{case['sign']:+d}.npz"
        with np.load(DESK / key) as z:
            stamps, rgb, xy, logged = (
                z[k] for k in ("close_t", "close_rgb", "close_px", "ends_px")
            )
        spins = [e for e in row["events"] if e["state"] == "spin"]
        saved.append(row["id"])
        groups.add(case["group"])
        for j, spin in enumerate(spins):
            t = stamps - (spin["t"] + spin["probe_ms"])
            # Handover established order from the table-camera route. Neither
            # the sign of ballast nor a later image is used to select order.
            order = spin["direction"]
            with np.load(DESK / f"samples/{row['id']:05d}_{j}.npz") as z:
                pose = z["truth_pose"]
            for k in np.flatnonzero((t >= 0) & (t < 3360)):
                decisions = {}
                for name, v in variants(rgb[k], order):
                    if name == "original":
                        np.testing.assert_array_equal(v, xy[k])
                    fit = observe(v)
                    points = (
                        fit[1][[0, -1]].ravel()
                        if fit is not None
                        else np.full(4, np.nan)
                    )
                    if name == "original":
                        np.testing.assert_allclose(
                            points, logged[k].ravel(), rtol=0, atol=1e-8, equal_nan=True
                        )
                        decisions["reversed_after_fit"] = accepted(points[[2, 3, 0, 1]])
                    decisions[name] = accepted(points)
                # Only after the decisions, compare with the projection of
                # directed geometry in the recorded wrist frame.
                p, a = pose[t[k], :3], pose[t[k], 3:6]
                ref = RIG[VIEW].project(p * 1e-3 + np.outer([-0.06, 0.06], a))
                target = ref[1] - ref[0]
                unit = target / max(np.linalg.norm(target), 1e-9)
                for name, pts in decisions.items():
                    ok = bool(np.isfinite(pts).all())
                    angle = None
                    if ok:
                        line = pts[2:] - pts[:2]
                        angle = np.rad2deg(
                            np.arccos(
                                np.clip(line @ unit / np.linalg.norm(line), -1, 1)
                            )
                        )
                    stats[name].append((row["id"], ok, angle))
        print(key, len(spins), round(monotonic() - tic, 2), flush=True)
    summary = {
        "scope": "First recorded mirror pair per desk group, all after-release 0 <= exposure < 3360 ms",
        "ids": saved,
        "placements": len(saved),
        "pairs": len(groups),
    }
    for name, items in stats.items():
        bad = [idx for idx, ok, angle in items if ok and angle > 90]
        angles = np.array([a for _, ok, a in items if ok])
        summary[name] = {
            "frames": len(items),
            "accepted": len(angles),
            "abstentions": len(items) - len(angles),
            "wrong_direction": len(bad),
            "wrong_placements": sorted(set(bad)),
            "angle_median_p90_max_deg": np.round(
                np.quantile(angles, [0.5, 0.9, 1]), 5
            ).tolist()
            if len(angles)
            else None,
        }
    REPORT.mkdir(parents=True, exist_ok=True)
    (REPORT / "rgb.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    print(summary, flush=True)


if __name__ == "__main__":
    audit()
