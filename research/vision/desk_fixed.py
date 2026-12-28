"""Isolated renderer diagnostic only. No actor or forecast model receives pixels.

Use archived q solely to keep a rendered scene identical for paired detector
measurements. A native Mesa archive exercises the same path as a control.
Never supply new frames to any missing trial, decision or performance metric.
"""

import hashlib
import os

import numpy as np
from desk_images import compare_frame, statistics
from desk_segments import MESA, OUT, csv_rows, dump, paths, split, validate
from desk_signals import capture_name
from spin_camera import observe, read

EXPOSURES = np.r_[np.arange(-100, 261, 40), 700, 1660, 2660, 3300]


def fingerprint(a):
    return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()


def optical_check(rig, folder, row, control=False):
    from pick_eye import Station

    archive = folder / capture_name(row["case"])
    serial = row["id"]
    series = split(row["events"], row["elapsed_ms"])
    if not series or not series[0].complete:
        return []
    initial = series[0]
    e = initial.event
    stamps = initial.start + EXPOSURES
    with np.load(archive) as z:
        time = z["close_t"]
        idx = np.searchsorted(time, stamps)
        np.testing.assert_array_equal(time[idx], stamps)
        hand = z["handoffs"]
        remount = np.searchsorted(hand[:, 0], stamps, side="right") - 1
        assert (remount == remount[0]).all() and remount[0] >= 0
        station = hand[remount[0]]
        assert tuple(station[1:3]) == (e["side"], e["direction"])
        camera = Station(rig, station[3:], e["side"])
        rgb = z["close_rgb"][idx]
        xy = z["ends_px"][idx]
        q = z["q"][stamps]
    records = []
    for i, t in enumerate(stamps):
        candidate = camera.image(q[i])
        if control:
            np.testing.assert_array_equal(candidate, rgb[i])
        bands = read(candidate)[:: e["direction"]]
        fit = observe(bands)
        measured = np.full((2, 2), np.nan) if fit is None else fit[1][[0, -1]]
        paired = compare_frame(rgb[i], candidate, xy[i], measured, "close_rgb")
        if control:
            np.testing.assert_allclose(measured, xy[i], atol=1e-10, rtol=0)
        reverse = False
        if paired["max_joint_px"] is not None:
            u, v = xy[i][1] - xy[i][0], measured[1] - measured[0]
            reverse = bool(u @ v < 0)
        records.append(
            {
                "source": "mesa_control" if control else folder.name,
                "id": serial,
                "exposure_ms": int(t),
                "relative_ms": int(EXPOSURES[i]),
                "source_sha256": fingerprint(rgb[i]),
                "software_sha256": fingerprint(candidate),
                "reversed": int(reverse),
                **paired,
            }
        )
    return records


def readiness(records):
    probes = {}
    for item in records:
        if int(item["relative_ms"]) < 0:
            probes.setdefault(int(item["id"]), []).append(item)
    counts = {}
    for key, frames in probes.items():
        assert len(frames) == 3
        counts[key] = [
            sum(int(f[name]) for f in frames) for name in ("original_seen", "mesa_seen")
        ]
    return {
        "usable_counts": counts,
        "gained": [i for i, (a, b) in counts.items() if a < 2 <= b],
        "lost": [i for i, (a, b) in counts.items() if b < 2 <= a],
    }


def run():
    if (
        os.environ.get("MUJOCO_GL") != "egl"
        or os.environ.get("LIBGL_ALWAYS_SOFTWARE") != "1"
        or not os.environ.get("__EGL_VENDOR_LIBRARY_FILENAMES", "").endswith(
            "/50_mesa.json"
        )
    ):
        raise RuntimeError(
            "Use the software EGL configuration in research/vision/run.sh"
        )
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    from OpenGL import GL
    from pick_world import Camera, build

    rig = Camera(build(visual=True))
    try:
        rig.r._gl_context.make_current()
        result = {
            "renderer": GL.glGetString(GL.GL_RENDERER).decode(),
            "vendor": GL.glGetString(GL.GL_VENDOR).decode(),
            "relative_ms": EXPOSURES.tolist(),
        }
        assert (
            "mesa" in result["vendor"].lower()
            and "llvmpipe" in result["renderer"].lower()
        )
        control = MESA / "sweep/planned"
        _, rows = validate(control, "mesa_sweep")
        records = optical_check(rig, control, rows[0], control=True)
        assert len(records) == len(EXPOSURES)
        result["mesa_control"] = statistics(records)
        for scope in ("sweep", "grips"):
            for folder in paths(scope):
                _, rows = validate(folder, scope)
                chosen = [r for r in rows if r["case"]["pair"] == 0]
                photos = []
                for row in chosen:
                    photos.extend(optical_check(rig, folder, row))
                result[folder.name] = {
                    "archives": len(chosen),
                    "with_first_round": len({x["id"] for x in photos}),
                    "all": statistics(photos),
                    "probe_readiness": readiness(photos),
                    "reversed": sum(x["reversed"] for x in photos),
                    "probe": statistics([x for x in photos if x["relative_ms"] < 0]),
                    "to_240_ms": statistics(
                        [x for x in photos if 0 <= x["relative_ms"] <= 220]
                    ),
                }
                print(folder.name, result[folder.name]["all"], flush=True)
                records.extend(photos)
        dump(OUT / "fixed_pose.json", result)
        csv_rows(OUT / "fixed_pose.csv", records)
    finally:
        rig.close()


if __name__ == "__main__":
    run()
