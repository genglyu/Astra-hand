"""Where can a spectator move without exposing the retained card? Fixed-seat ray tests."""

import json

import numpy as np
from scipy.spatial.transform import Rotation
from snap import OUT, explicit
from snap_play import CONTROL, material
from snap_visibility import TARGET, faces


def examine():
    with np.load(CONTROL) as f:
        a = dict(f)
    with np.load(OUT / "snap.npz") as f:
        q = f["qpos"]
    m = material(a)
    center = (a["c"] + a["R"] @ TARGET) * 0.001
    view = a["eye"] - center
    right = np.cross(a["R"][:, 1], view)
    right /= np.linalg.norm(right)
    up = np.cross(view, right)
    up /= np.linalg.norm(up)
    angles = np.arange(-18.0, 19.0, 2.0)
    moments = np.r_[
        140,
        220,
        270,
        340,
        370,
        385,
        400,
        425,
        450,
        475,
        500,
        560,
        650,
        725,
        825,
        975,
        1150,
        1280,
        1370,
        1500,
        1600,
        1700,
        1810,
        1858,
    ]
    data = np.zeros((len(angles), len(angles), len(moments), 2, 5))
    eyes = np.array(
        [
            [
                center
                + Rotation.from_rotvec(
                    np.radians(h) * up - np.radians(v) * right
                ).apply(view)
                for h in angles
            ]
            for v in angles
        ]
    )
    for k, t in enumerate(moments):
        d = explicit(m, q[t])
        for v, h in np.ndindex(eyes.shape[:2]):
            data[v, h, k] = faces(m, d, eyes[v, h], n=17)
    area = data[:, :, :, 0, 0] / np.maximum(data[:, :, :, 1, 0], 1.0e-10)
    leak = area[:, :, moments >= 1358].max(2)
    flash = area[:, :, moments >= 385].max(2)
    early = (1 / area[:, :, moments < 280]).max(2)
    front = (data[:, :, :, 1, 2] / np.maximum(data[:, :, :, 1, 3], 1.0e-10))[
        :, :, moments >= 1358
    ].min(2)
    accepted = (leak < 0.05) & (early < 0.04) & (front > 0.72)

    def ranges(mask):
        pos = np.where(angles == 0)[0][0]
        result = [0, 0]
        for k, sign in enumerate([-1, 1]):
            for i in range(pos, len(angles) if sign == 1 else -1, sign):
                if not mask[i]:
                    break
                result[k] = int(angles[i])
        return result

    zero = len(angles) // 2
    report = {
        "step_deg": 2,
        "grid": angles.tolist(),
        "accepted": int(accepted.sum()),
        "total": int(accepted.size),
        "yaw_deg": ranges(accepted[zero]),
        "pitch_deg": ranges(accepted[:, zero]),
        "radius_deg": max(
            [
                int(r)
                for r in angles
                if r >= 0
                and accepted[np.hypot(angles[:, None], angles[None, :]) <= r].all()
            ],
            default=None,
        ),
        "leak_pct": (100 * leak).round(3).tolist(),
    }
    print({k: v for k, v in report.items() if k != "leak_pct"})
    np.savez_compressed(
        OUT / "seats.npz",
        angles=angles,
        ms=moments,
        eyes=eyes,
        visibility_sr=data,
        leak=leak,
        flash=flash,
        pass_mask=accepted,
    )
    (OUT / "seats.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    examine()
