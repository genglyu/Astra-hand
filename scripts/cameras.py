"""Ray-test hypothetical pen end markers against the vendor visual triangle meshes."""

import itertools
import json

import mujoco as mj
import numpy as np
from demo import OUT
from hand import axis, model

AIM = np.array([-0.05, 0, 0.100])
DIST = 0.55
WIDTH, HEIGHT = 1280, 960
WIDTH_M = 0.32
FOCAL = WIDTH * DIST / WIDTH_M
PAD = 26
MIN_GAP = 60
# The model uses one camera rig in a common Z-up frame for both tasks.
CANDIDATES = np.array(list(itertools.product(range(-165, 181, 15), range(0, 76, 15))))
AZ, EL = np.deg2rad(CANDIDATES.T)
DIR = np.stack([np.cos(AZ) * np.cos(EL), np.sin(AZ) * np.cos(EL), np.sin(EL)], axis=1)
CAM = AIM + DIST * DIR
RIGHT = np.stack([-np.sin(AZ), np.cos(AZ), np.zeros_like(AZ)], axis=1)
UP = np.cross(DIR, RIGHT)
BASIS = np.stack((RIGHT, -UP, -DIR), axis=1)
WINDOWS = {"charge": (180, 1585), "flip": (140, 750)}


def project(points):
    diff = points[:, None, :] - CAM
    coords = np.einsum("ijk,nik->nij", BASIS, diff)
    assert (coords[:, :, 2] > 0).all()
    return coords[:, :, :2] * FOCAL / coords[:, :, 2, None] + [WIDTH / 2, HEIGHT / 2]


def test(hand, task):
    d = mj.MjData(hand)
    start, end = WINDOWS[task]
    with np.load(OUT / f"{task}.npz") as data:
        q = data["qpos"][start : end + 1]
    # Matrix taking the palm-up MuJoCo trial into the exported Z-up frame.
    rot = (
        np.eye(3)
        if task == "charge"
        else np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    )
    local = CAM @ rot
    groups = np.array([0, 1, 0, 0, 0, 0], dtype=np.uint8)
    hit = np.empty(len(CAM), dtype=np.int32)
    dist = np.empty(len(CAM))
    direction = axis(q[:, 25:29])
    center = q[:, 22:25]
    penid = hand.body("pen").id
    marked = np.stack(
        [center + sign * 0.063 * direction for sign in [-1.0, 1.0]], axis=1
    )
    clear = np.empty((len(q), len(CAM), 2), dtype=bool)
    # Reverse rays from the centres of the two marker rings at +/-63 mm.
    # Only the visual hand group can occlude a marker. The pen is excluded.
    for i, pose in enumerate(q):
        d.qpos[:] = pose
        mj.mj_fwdPosition(hand, d)
        for k, point in enumerate(marked[i]):
            vec = local - point
            lengths = np.linalg.norm(vec, axis=1)
            mj.mj_multiRay(
                hand,
                d,
                point,
                (vec / lengths[:, None]).ravel(),
                groups,
                True,
                penid,
                hit,
                dist,
                None,
                len(CAM),
                1.0,
            )
            clear[i, :, k] = (dist < 0) | (dist > lengths)
    uv = np.stack([project(marked[:, j] @ rot.T) for j in range(2)], axis=2)
    inside = ((uv >= PAD) & (uv < [WIDTH - PAD, HEIGHT - PAD])).all(axis=-1)
    sep = np.linalg.norm(uv[:, :, 0] - uv[:, :, 1], axis=-1)
    visible = (clear & inside).all(2) & (sep >= MIN_GAP)
    physical = np.stack(
        [project((center + sign * 0.071 * direction) @ rot.T) for sign in [-1.0, 1.0]],
        axis=2,
    )
    speed = np.linalg.norm(np.diff(physical, axis=0), axis=3) * 1000
    return {
        "uv": uv,
        "points": marked @ rot.T,
        "visible": visible,
        "clear": clear,
        "inside": inside,
        "sep": sep,
        "peak_px_s": speed.max((0, 2)),
    }


def stereo_errors(scene, left, right):
    """Triangulate from noisy pixels. Measure against the pose at left exposure."""

    def ray(uv, cam):
        xy = (uv - [WIDTH / 2, HEIGHT / 2]) / FOCAL
        return np.concatenate((xy, np.ones_like(xy[..., :1])), axis=-1) @ BASIS[cam]

    def reconstruct(a, b):
        ra, rb = ray(a, left), ray(b, right)
        M = np.stack((ra, -rb), axis=-1)
        Mt = M.swapaxes(-1, -2)
        rhs = Mt @ (CAM[right] - CAM[left])
        depth = np.linalg.solve(Mt @ M, rhs[..., None])[..., 0]
        pa = CAM[left] + depth[..., 0:1] * ra
        pb = CAM[right] + depth[..., 1:2] * rb
        return (pa + pb) / 2

    def unit(points):
        v = points[:, 1] - points[:, 0]
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    # Match the times and noise across skew conditions. Only use frames where
    # both end rings remain in view throughout the entire comparison.
    vis = scene["visible"]
    n = len(vis) - 4
    times = np.flatnonzero(
        vis[:n, left]
        & vis[:n, right]
        & vis[1 : n + 1, right]
        & vis[2 : n + 2, right]
        & vis[4:, right]
    )
    a = scene["uv"][times, left]
    ref = scene["points"][times]
    np.testing.assert_allclose(
        reconstruct(a, scene["uv"][times, right]), ref, atol=1e-10
    )
    rng = np.random.default_rng(50123)
    noise = rng.normal(scale=0.5, size=(2, *a.shape))
    estimates = {"shared_observations": len(times), "pixel_noise_std": 0.5}
    for dt in [0, 1, 2, 4]:
        rec = reconstruct(a + noise[0], scene["uv"][times + dt, right] + noise[1])
        center = np.linalg.norm((rec - ref).mean(1), axis=-1) * 1000
        angle = np.rad2deg(np.arccos(np.clip((unit(rec) * unit(ref)).sum(1), -1, 1)))
        estimates[f"skew_{dt}_ms"] = {
            "center_error_p95_mm": float(np.percentile(center, 95)),
            "axis_error_p95_deg": float(np.percentile(angle, 95)),
        }
    return estimates


def rate(mask):
    return round(float(np.mean(mask)), 5)


def longest(mask):
    # The last sample is an endpoint of the last 1 ms interval.
    a = np.diff(np.r_[False, ~mask[:-1], False].astype(int))
    return int(np.max(np.flatnonzero(a == -1) - np.flatnonzero(a == 1), initial=0))


def describe(results, i):
    out = {"az_el_deg": CANDIDATES[i].tolist(), "optical_center_m": CAM[i].tolist()}
    for task, r in results.items():
        pp = float(r["peak_px_s"][i])
        mask = r["visible"][:, i]
        out[task] = {
            "both_markers": rate(mask),
            "max_gap_ms": longest(mask),
            "clear_of_hand": rate(r["clear"][:, i].all(1)),
            "in_frame": rate(r["inside"][:, i].all(1)),
            "min_gap_px": float(r["sep"][:, i].min()),
            "peak_px_s": pp,
            "one_px_exposure_us": 1e6 / pp,
        }
    return out


def choose(results):
    candidates = np.transpose(np.triu_indices(len(DIR), 1))
    angle = np.rad2deg(
        np.arccos(
            np.clip(
                np.sum(DIR[candidates[:, 0]] * DIR[candidates[:, 1]], axis=1), -1, 1
            )
        )
    )
    valid = (angle >= 45) & (angle <= 95)
    a, b = candidates[valid].T
    angle = angle[valid]
    stereo = []
    union = []
    quality = []
    # Full two-view visibility is required for direct triangulation. One view
    # gives only 2-D support during an occlusion, so report it separately.
    for r in results.values():
        vis = r["visible"].astype(float)
        joint = (vis.T @ vis) / len(vis)
        share = joint[a, b]
        stereo.append(share)
        union.append(vis.mean(0)[a] + vis.mean(0)[b] - share)
        quality.append(np.minimum(r["sep"][:, a].min(0), r["sep"][:, b].min(0)))
    score = np.min(stereo, 0) + 0.5 * np.mean(stereo, 0) + np.min(union, 0)
    score += 0.03 * np.minimum(np.min(quality, 0) / 220, 1)
    score -= 0.01 * abs(angle - 70) / 25
    win = int(np.argmax(score))
    x, y = int(a[win]), int(b[win])
    report = {
        "aim_m": AIM.tolist(),
        "resolution": [WIDTH, HEIGHT],
        "fx_fy_px": FOCAL,
        "distance_m": DIST,
        "workspace_width_m": WIDTH_M,
        "candidates": len(DIR),
        "half_marker_distance_m": 0.063,
        "edge_margin_px": PAD,
        "required_separation_px": MIN_GAP,
        "angle_deg": float(angle[win]),
        "A": describe(results, x),
        "B": describe(results, y),
    }
    for task, r in results.items():
        mask = r["visible"][:, x] & r["visible"][:, y]
        any_view = r["visible"][:, x] | r["visible"][:, y]
        report[task] = {
            "window_ms": list(WINDOWS[task]),
            "stereo_fraction": rate(mask),
            "at_least_one_fraction": rate(any_view),
            "longest_stereo_gap_ms": longest(mask),
            "longest_no_view_ms": longest(any_view),
            "synthetic_triangulation": stereo_errors(r, x, y),
        }
    return report


def main():
    hand = model()
    report = choose({name: test(hand, name) for name in WINDOWS})
    (OUT / "cameras.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
