"""Export the measured transforms to Cycles at integer multiples of 5 ms."""

import argparse
import json

import numpy as np
from hand import ROOT
from magic_model import OUT

CACHE = ROOT / ".cache/magic"


def assembly(task, *, low=False):
    if low and task not in ("scanpick", "nailpick", "edgepick", "wristrise", "cups"):
        raise ValueError("No alternate low-mount trajectory for " + task)
    if task in ("dualleft", "dualright", "passleft", "passright", "roundtrip"):
        from dual_trial import MIRROR, model
        from magic_coin import rim
        from wrist_sensor import LEFT_RIG, LOW, RIG, R, parts

        sensors = []
        for k, B in ((RIG, np.eye(3)), (LEFT_RIG, MIRROR)):
            sensors.append(
                {
                    "name": k,
                    "parts": [(B @ p).tolist() for p in parts(LOW, flange=True)],
                    "orientation": (B @ R @ B).tolist(),
                    "radius": 2.5,
                }
            )
        return model(True), {"rim": rim().tolist(), "cameras": sensors}
    if task in ("nailpick", "edgepick", "scanpick"):
        from magic_coin import rim

        data = {"rim": rim().tolist(), "camera": wrist(low=low)}
        if task in ("nailpick", "scanpick"):
            from nail_coin_model import model
            from nails import DIGITS, profile
            from scipy.spatial import ConvexHull

            data["nails"] = {}
            for digit in DIGITS:
                points = profile(digit) * 1e3
                hull = ConvexHull(points)
                faces = hull.simplices.copy()
                p, q, r = points[faces].transpose(1, 0, 2)
                flip = (np.cross(q - p, r - p) * hull.equations[:, :3]).sum(1) < 0.0
                faces[flip] = faces[flip, ::-1]
                data["nails"]["right_" + digit + "_DP"] = [
                    points.tolist(),
                    faces.tolist(),
                ]
        else:
            from rim_coin import model
        if task == "scanpick":
            from nail_scan import RAISE

            m = model(True, surface_mm=RAISE, low=low)
        else:
            m = model(True, low=low)
        k = m.geom("surface").id
        data["table"] = {
            "pos": m.geom_pos[k].tolist(),
            "quat": m.geom_quat[k].tolist(),
            "half_mm": (m.geom_size[k] * 1e3).tolist(),
        }
        return m, data
    if task == "cups":
        from magic_cups_model import HT, ORIGIN, RAD, TOP, UP, WALL, K, N, R, model

        return model(True, low=low), {
            "camera": wrist(low=low),
            "vessel": {
                "outer": R,
                "slope": K,
                "facets": N,
                "wall": WALL,
                "height": HT,
                "inside": TOP,
                "table": ORIGIN.tolist(),
                "axes": UP.tolist(),
                "ball": RAD,
            },
        }
    if task in (
        "drop",
        "leveldrop",
        "wristdrop",
        "delayed",
        "catchdrop",
        "lowdrop",
        "peekdrop",
        "widedrop",
        "palmdrop",
    ):
        from magic_coin import model, rim

        data = {"rim": rim().tolist()}
        if task not in ("drop", "leveldrop"):
            data["camera"] = wrist(low=task == "lowdrop")
        if task in ("palmdrop", "widedrop"):
            from palm_optics import LANES, RACK, WIDE, blocks

            lanes = WIDE if task == "widedrop" else LANES
            data["light_guides"] = {
                "name": RACK,
                "boxes": [
                    [name, p.tolist(), s.tolist()] for name, p, s in blocks(lanes)
                ],
                "lanes": lanes.tolist(),
            }
        return model(
            True,
            wrist="camera" in data,
            low=task == "lowdrop",
            curtain="wide" if task == "widedrop" else "light_guides" in data,
            mu=0.45 if task == "leveldrop" else 0.75,
        ), data
    if task == "pinch":
        from pinch_model import SHEET, build

        return build(), {
            "card": SHEET.body_names("a"),
            "second": SHEET.body_names("b"),
            "stock": SHEET.specs(),
        }
    if task in ("rise", "guidedrise", "wristrise"):
        from magic_rise_model import DEFAULT, build, parts

        payload = {
            "packet": {k: [p.tolist(), h.tolist()] for k, (p, h) in parts().items()},
            "card": DEFAULT.body_names(),
            "stock": DEFAULT.specs(),
        }
        if task == "wristrise":
            payload["camera"] = wrist(low=low)
        return build(
            True,
            fric=0.2 if task == "rise" else 0.4,
            wrist="camera" in payload,
            low=low,
        ), payload
    raise ValueError(task)


def wrist(*, low=False):
    from wrist_sensor import LOW, RIG, P, R, parts

    return {
        "parts": [p.tolist() for p in parts(LOW if low else P)],
        "orientation": R.tolist(),
        "name": RIG,
    }


def prepare(task, view):
    from export import samples

    key = f"t800_{task}_{view}"
    CACHE.mkdir(parents=True, exist_ok=True)
    model, props = assembly(task)
    if "card" in props:
        from magic_print import face

        face()
    (CACHE / (task + "_data.json")).write_text(json.dumps(props, allow_nan=False))
    with np.load(OUT / (task + ".npz")) as z:
        step = round(0.001 / float(z["dt"]))
        q = z["qpos"][::step]
    poses, times = samples(key, model, {"qpos": q})
    if task == "pinch":
        # A single rigid change of basis mounts the fixed hand with gravity
        # down. Every link, both free roots and all sixteen hinges move together.
        from pinch_model import CENTER, axes
        from scipy.spatial.transform import Rotation

        rotation = Rotation.from_matrix(
            np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]]) @ axes().T
        )
        poses[:, :, :3] = (
            poses[:, :, :3] - CENTER * 0.001
        ) @ rotation.as_matrix().T + [0.0, 0.0, 1.3]
        quats = poses[:, :, 3:].reshape(-1, 4)
        poses[:, :, 3:] = (
            (rotation * Rotation.from_quat(quats, scalar_first=True))
            .as_quat(scalar_first=True)
            .reshape(poses[:, :, 3:].shape)
        )
        names = [model.body(i).name for i in range(model.nbody)]
        np.savez_compressed(
            ROOT / ".cache" / (key + "_poses.npz"),
            poses=poses,
            names=names,
            indices=times,
        )
    return key, len(q) - 1


def draw(task, views, times=None, *, spp=30, force=False):
    from stage_render import render

    for view in views:
        key, end = prepare(task, view)
        ticks = range(0, end, 20) if times is None else times
        if min(ticks) < 0 or max(ticks) > end or any(t % 5 for t in ticks):
            raise ValueError(
                "Each time must map to a recorded pose and be a multiple of 5 ms."
            )
        render(key, ticks, spp=spp, force=force)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task")
    p.add_argument("views", nargs="+")
    p.add_argument("--times", nargs="+", type=int)
    p.add_argument("--spp", type=int, default=30)
    p.add_argument("--force", action="store_true")
    draw(**vars(p.parse_args()))
