"""Record a fixed calibrated RGB view of the Wave pinch with exposed margin marks."""

import argparse
import os
import subprocess
from xml.etree import ElementTree as ET

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco as mj
import numpy as np
from card_data import HERE, save, write
from card_tracking import COLORS, track
from magic_model import OUT
from PIL import Image
from pinch_model import CENTER, SHEET, build, geometry
from t800_model import text

SIZE = (960, 768)
CAMERA_HZ = 80
FIRST = 0.30
LAST = 2.30
FOLDER = HERE / "wave"


def optics(root, stock, rot):
    """Only the camera model has coloured disks. Zero mass and no collisions."""
    w = root.find("worldbody")
    fovy = 2 * np.rad2deg(np.arctan(0.046 / 0.55))
    axis = np.r_[rot[:, 1], rot[:, 0]]
    ET.SubElement(
        w,
        "camera",
        name="gauge",
        pos=text(CENTER * 0.001 - rot[:, 2] * 0.55),
        xyaxes=text(axis),
        fovy=str(fovy),
    )

    def mark(parent, key, xyz, R=None):
        rgb = np.array(Image.new("RGB", (1, 1), COLORS[key]))[0, 0] / 255.0
        g = ET.SubElement(
            parent,
            "geom",
            type="cylinder",
            pos=text(np.array(xyz) * 0.001),
            size=".00136 .000006",
            density="0",
            mass="0",
            group="1",
            contype="0",
            conaffinity="0",
            rgba=text(np.r_[rgb, 1.0]),
        )
        if R is not None:
            g.set("xyaxes", text(np.r_[R[:, 0], R[:, 1]]))

    for side in (-1, 1):
        mark(w, "rail", CENTER + rot @ np.r_[40.5, side * 25.0, 0.0], rot)
        for k, x in [("a", 29.0), ("b", -29.0)]:
            # Centres of the two printed dots are 16 mm apart along the length.
            y = side * 8.0 - (20.0 if k == "b" else 0.0)
            j = round(y / (stock.pitch * 1e3))
            body = stock.body_names(k)[stock.panels // 2 + j]
            mark(
                w.find(f".//body[@name='{body}']"),
                k,
                [x, y - j * stock.pitch * 1e3, -stock.thickness_mm / 2 - 0.009],
            )


def frames(q):
    m = build(optical=True)
    w, h = SIZE
    d = mj.MjData(m)
    m.vis.global_.offwidth = w
    m.vis.global_.offheight = h
    m.vis.quality.offsamples = 4
    m.vis.headlight.ambient[:] = 0.59
    m.vis.headlight.diffuse[:] = 0.5
    m.vis.headlight.specular[:] = 0.14
    m.vis.map.znear = 0.015
    m.vis.map.zfar = 15.0
    opt = mj.MjvOption()
    opt.geomgroup[2:] = 0
    opt.sitegroup[:] = 0
    with mj.Renderer(m, width=w, height=h) as r:
        for row in q:
            d.qpos[:] = row
            mj.mj_fwdPosition(m, d)
            r.update_scene(d, camera="gauge", scene_option=opt)
            yield r.render()


def render(z, only_preview=False):
    idx = np.rint(
        np.arange(FIRST, LAST + 0.0001, 1.0 / CAMERA_HZ) / float(z["dt"])
    ).astype(int)
    q = z["qpos"][idx]
    FOLDER.mkdir(parents=True, exist_ok=True)
    if only_preview:
        for j, f in enumerate(frames(q[[0, -1]])):
            Image.fromarray(f).save(FOLDER / f"edge_{j}.png")
        return
    path = FOLDER / "camera.mp4"
    temp = path.with_suffix(".part.mp4")
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{SIZE[0]}x{SIZE[1]}",
        "-r",
        str(CAMERA_HZ),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "10",
        "-threads",
        "4",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(temp),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        try:
            for j, f in enumerate(frames(q)):
                if j in (0, len(q) - 1):
                    Image.fromarray(f).save(FOLDER / f"edge_{int(j > 0)}.png")
                proc.stdin.write(f.tobytes())
        finally:
            proc.stdin.close()
    if proc.returncode:
        raise RuntimeError("Could not encode optical record")
    temp.replace(path)


def logs(z):
    """Synthetic sensor channels. The inverse estimate never sees contact pairs
    between the sheets or their free-body pose, friction or deformation.
    """
    from card_wrench import calibration, convert
    from scipy.ndimage import uniform_filter1d

    cfg = {
        "origin": "simulation",
        "method": "pinch",
        "interface": "card_card",
        "sources": ["joint", "tactile"],
        "material_id": "simulated_stock_200um",
        "condition_id": "baseline_076N",
        "specimen_id": "sim_pair_01",
        "face_pair": "symmetric",
        "direction": "long",
        "pass": 1,
        "pads": "encoders",
        "encoder_lag_ms": 4.0,
        "joint_lag_ms": 4.0,
        "tactile_lag_ms": 20.0,
        "camera_lag_ms": 0.0,
        "video_start_s": FIRST,
        "mass_a_g": SHEET.mass * 1e3,
        "mass_b_g": SHEET.mass * 1e3,
        "gravity_t_m_s2": 9.81,
        "gravity_n_m_s2": 0.0,
        "speed_mm_s": 5.0 / (1.48 * 0.88),
        "marker_offsets_mm": {"a": [0.0, -29.0], "b": [-20.0, 29.0]},
        "regions_px": {
            "rail": [60, 4, 880, 84],
            "a": [210, 88, 750, 192],
            "b": [70, 552, 570, 695],
        },
        "geometry": geometry(),
    }
    FOLDER.mkdir(parents=True, exist_ok=True)
    save(FOLDER / "config.json", cfg)
    keys = calibration(build())
    dt = float(z["dt"])
    # Match the pass band before comparing channels. This is an offline
    # result. Symmetric averaging must not be used as a causal slip detector.
    window = round(0.024 / dt) + 1
    pick = lambda freq: np.rint(np.arange(0.24, 2.36, 1.0 / freq) / dt).astype(int)
    measured = pick(180)
    forces = uniform_filter1d(z["forces"], size=window, axis=0)[measured] @ z["axes"]
    write(
        FOLDER / "tactile.csv",
        {
            "time_s": measured * dt + 0.020,
            "a_normal_n": forces[:, 0, 2],
            "a_tangent_n": forces[:, 0, 1],
            "b_normal_n": -forces[:, 1, 2],
            "b_tangent_n": forces[:, 1, 1],
        },
    )
    sample = pick(500)
    q = z["qpos"][sample, :9]
    rows = {
        "time_s": sample * dt + 0.004,
        **{k + "_rad": v for k, v in zip(keys, q.T, strict=True)},
    }
    write(FOLDER / "encoders.csv", rows)
    signal = uniform_filter1d(z["residual_nm"], size=window, axis=0)[sample]
    rows.update({k + "_residual_nm": v for k, v in zip(keys, signal.T, strict=True)})
    write(FOLDER / "torques.csv", rows)
    convert(FOLDER, replace=True)
    track(FOLDER, replace=True)
    from card_gauge import run

    print(run(FOLDER))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reuse-video", action="store_true")
    with np.load(OUT / "pinch.npz") as z:
        if not p.parse_args().reuse_video:
            render(z)
        logs(z)
