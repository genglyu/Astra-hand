"""Extract planar motion from a fixed camera and pairs of colour dots on external tabs.

The dot baseline is parallel to the shear axis. Every track is checked
independently. An unobserved marker never inherits a previous location.
"""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from card_data import COLORS, LENGTHS, Invalid, require, write
from PIL import Image
from scipy import ndimage as ndi


def media(path):
    """Use decoded presentation timestamps. Never infer timing from nominal fps."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height:frame=best_effort_timestamp_time",
        "-of",
        "json",
        str(path),
    ]
    spec = json.loads(subprocess.check_output(cmd))
    require(len(spec.get("streams", [])) == 1, "No video stream")
    s = spec["streams"][0]
    w, h = s["width"], s["height"]
    stamps = [float(v["best_effort_timestamp_time"]) for v in spec["frames"]]
    require(
        len(stamps) > 2 and np.all(np.diff(stamps) > 0), "Video has invalid timestamps"
    )
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-threads",
        "2",
        "-noautorotate",
        "-i",
        str(path),
        "-map",
        "0:v:0",
        "-fps_mode",
        "passthrough",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        try:
            for t in stamps:
                frame = proc.stdout.read(w * h * 3)
                require(len(frame) == w * h * 3, "Video ended before last timestamp")
                yield t - stamps[0], np.frombuffer(frame, np.uint8).reshape(h, w, 3)
            require(not proc.stdout.read(1), "Time and frame counts disagree")
            require(proc.wait() == 0, "Video decode failed")
        finally:
            if proc.poll() is None:
                # An invalid optical frame can stop the consumer mid-stream.
                proc.kill()
                proc.wait()
            proc.stdout.close()


def chroma(rgb):
    r, g, b = np.moveaxis(rgb.astype(np.float32), -1, 0)
    return np.arctan2(1.7320508 * (g - b), 2 * r - g - b)


def circles(hue, saturated, color, roi=None):
    x0, y0, x1, y1 = roi if roi else (0, 0, hue.shape[1], hue.shape[0])
    require(
        0 <= x0 < x1 <= hue.shape[1] and 0 <= y0 < y1 <= hue.shape[0],
        "ROI outside raw video frame",
    )
    target = chroma(np.array(Image.new("RGB", (1, 1), color)))[0, 0]
    dr = np.abs(hue[y0:y1, x0:x1] - target)
    mask = ((dr < 0.305) | (dr > 2 * np.pi - 0.305)) & saturated[y0:y1, x0:x1]
    lab, n = ndi.label(mask)
    centers = []
    sizes = []
    for i, (v, u) in enumerate(ndi.find_objects(lab, n), 1):
        h, w = v.stop - v.start, u.stop - u.start
        if min(h, w) < 5 or max(h / w, w / h) > 1.45:
            continue
        if (
            min(u.start, v.start) == 0
            or u.stop == mask.shape[1]
            or v.stop == mask.shape[0]
        ):
            continue
        y, x = np.nonzero(lab[v, u] == i)
        if len(y) < 24 or len(x) < 0.56 * h * w or len(x) > 0.955 * h * w:
            continue
        centers.append((x0 + u.start + x.mean() + 0.5, y0 + v.start + y.mean() + 0.5))
        sizes.append(len(x))
    require(
        len(centers) == 2 and max(sizes) < 1.55 * min(sizes),
        f"{color}: missing, ambiguous or clipped dot pair",
    )
    a, b = sorted(centers)
    ctr = (np.array(a) + b) * 0.5
    v = np.subtract(b, a)
    length = np.linalg.norm(v)
    require(
        length >= 24.0 and v[0] > 0.64 * length,
        "Dot pair too small or too steep. Film in landscape with motion to the right",
    )
    return ctr, v / length, length


def extract(frames, cfg):
    keys = (
        list(COLORS)
        if cfg["method"] == "pinch" and cfg.get("pads", "optical") == "optical"
        else ["rail", "a", "b"]
    )
    colors = COLORS | cfg.get("colors", {})
    sizes = LENGTHS | cfg.get("dot_spacing_mm", {})
    areas = cfg.get("regions_px", {})
    for k in keys:
        require(sizes[k] > 0, f"Bad marker separation {k}")
    samples = []
    first = None
    for t, rgb in frames:
        hue = chroma(rgb)
        saturated = (np.ptp(rgb, axis=-1) > 56) & (np.max(rgb, axis=-1) > 87)
        obs = {}
        for k in keys:
            try:
                obs[k] = circles(hue, saturated, colors[k], areas.get(k))
            except Invalid as err:
                raise Invalid(f"{t:.4f}s, {k}. {err}") from err
        if first is None:
            first = obs
        origin, axis, span = obs["rail"]
        normal = np.array([-axis[1], axis[0]])
        scale = span / sizes["rail"]
        theta = np.degrees(np.arctan2(*axis[::-1]))
        row = {
            "time_s": t + cfg.get("video_start_s", 0.0),
            "angle_deg": theta,
            "valid": 1,
        }
        for k in keys:
            pt, unit, px = obs[k]
            ratio = px / sizes[k] / scale
            require(
                abs(ratio - 1.0) < 0.04 and abs(px / first[k][2] - 1.0) < 0.024,
                f"{t:.4f}s, {k}: changing scale or inconsistent dot separation",
            )
            twist = np.degrees(np.arctan2(unit @ normal, unit @ axis))
            require(abs(twist) < 2.0, f"{t:.4f}s, {k}: pair not parallel to rail")
            # Undo apparent travel of an off-axis mark produced by in-plane
            # rotation about its known reference point on the corresponding card.
            along, across = cfg.get("marker_offsets_mm", {}).get(k, [0.0, 0.0])
            pt = (
                pt - origin - scale * (along * unit + across * np.r_[-unit[1], unit[0]])
            )
            row[k + "_mm"] = pt @ axis / scale
            row[k + "_cross_mm"] = pt @ normal / scale
            row[k + "_deg"] = twist
        samples.append(row)
    require(len(samples) >= 8, "Not enough video frames")
    return {k: np.array([x[k] for x in samples]) for k in samples[0]}


def track(folder, replace=False):
    folder = Path(folder)
    cfg = json.loads((folder / "config.json").read_text())
    out = folder / "vision.csv"
    require(
        replace or not out.exists(),
        "vision.csv exists. Use --replace only to reanalyse the same video.",
    )
    results = extract(media(folder / cfg.get("video", "camera.mp4")), cfg)
    if cfg["method"] == "pinch" and cfg.get("pads") == "encoders":
        from card_wrench import projected_pads

        results.update(projected_pads(folder, cfg, results["time_s"]))
    write(out, results)
    print(out, len(results["time_s"]), "complete frames")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--replace", action="store_true")
    track(**vars(p.parse_args()))
