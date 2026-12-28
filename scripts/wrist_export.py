"""Write a self-contained, actuator-free inspection kit and verify its evidence."""

import argparse
import io
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from low_trials import HOLD
from magic_model import OUT
from peek_trials import entry
from PIL import Image
from wrist_coin import brass
from wrist_peek import PHOTOS
from wrist_profile import LOW
from wrist_review import SCHEMA, TIMES, detect, inspect, read

PACK = OUT / "wrist_review.zip"
REPORT = OUT / "wrist_review.json"
MODULES = ("wrist_review", "wrist_coin", "wrist_profile", "wrist_contour")
SOURCE = Path(__file__).resolve().parent
FILES = {
    "low": ("lowdrop", "low_preflight"),
    "original": ("catchdrop", "wrist_preflight"),
}
EXAMPLE = OUT / "review"


def meta(key):
    # The simulator has a fixed command delay, not a wall-clock ISP. Use a
    # declared hypothetical ready time for testing the transport checks.
    return {
        "schema": SCHEMA,
        "mount": key,
        "origin": "simulation",
        "timing": "illustrative 12 ms availability",
        "frames": [
            {"seq": 100 + i, "capture_ms": t, "ready_ms": t + 12}
            for i, t in enumerate(TIMES)
        ],
    }


def example(key):
    name, base = FILES[key]
    with np.load(OUT / (name + ".npz")) as z, np.load(OUT / (base + ".npz")) as x:
        return (
            x["nominal"],
            x["repeat"],
            [z[f"wrist_{t}"] for t in TIMES],
            x["poses_rad"],
        )


def encode(x):
    return (json.dumps(x, indent=2, allow_nan=False) + "\n").encode()


def materials():
    assert TIMES == PHOTOS
    for key in FILES:
        ref, current, imgs, poses = example(key)
        files = {
            "record.json": encode(meta(key)),
            "angles_rad.json": encode(
                {"open": poses[0].tolist(), "closed": poses[1].tolist()}
            ),
        }
        names = {
            "ref_open": ref[0],
            "ref_closed": ref[1],
            "now_open": current[0],
            "now_closed": current[1],
        }
        for t, im in zip(TIMES, imgs, strict=True):
            names[str(t)] = im
        for name, rgb in names.items():
            buf = io.BytesIO()
            Image.fromarray(rgb).save(buf, format="PNG")
            files[name + ".png"] = buf.getvalue()
        for name, data in files.items():
            yield key + "/" + name, data


def kit(check=False):
    files = {name + ".py": (SOURCE / (name + ".py")).read_bytes() for name in MODULES}
    deps = (SOURCE.parent / "requirements.txt").read_text().splitlines()
    files["requirements.txt"] = (
        "\n".join(v for v in deps if v.split("==")[0] in ("numpy", "scipy", "pillow"))
        + "\n"
    ).encode()
    files["README.md"] = (SOURCE.parent / "REVIEW.md").read_bytes()
    for name, b in materials():
        p = EXAMPLE / name
        if check:
            assert p.read_bytes() == b
        else:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b)
        files[name] = b
    if not check:
        temp = PACK.with_suffix(".part.zip")
        with ZipFile(temp, "w", compression=ZIP_DEFLATED) as z:
            for name, b in files.items():
                z.writestr("Wrist/" + name, b)
        temp.replace(PACK)
    with ZipFile(PACK) as z:
        assert not z.testzip() and len(z.namelist()) == len(files)
        for name, b in files.items():
            assert z.read("Wrist/" + name) == b
    for name in FILES:
        assert read(EXAMPLE / name)["verified"]


def faults():
    ref, now, images, _ = example("low")
    refused = {}

    def test(key, d=None, photos=images, current=now):
        v = inspect(meta("low") if d is None else d, ref, current, photos)
        assert not v["verified"], key
        refused[key] = v["reason"]

    test("reused_reference", current=ref)
    test("wrong_shape", photos=[img[:200] for img in images])
    test("wrong_mode", photos=[img[:, :, 0] for img in images])
    test("missing_file", photos=images[:-1])
    with np.load(OUT / "low_preflight.npz") as src:
        for key in ("shift", "tilt", "focal", "combined", "large"):
            test(key, current=src[key])
    for j in range(6):
        rec = meta("low")
        rec["frames"].pop(j)
        test(f"missing_{j}", d=rec)
        rec = meta("low")
        rec["frames"][j]["ready_ms"] += 50.0
        test(f"delay_{j}", d=rec)
        rec = meta("low")
        rec["frames"][j]["capture_ms"] -= 25.0
        test(f"time_{j}", d=rec)
        rec = images.copy()
        rec[j] = np.zeros_like(rec[j])
        test(f"black_{j}", photos=rec)
    for j in (1, 3, 5):
        rec = meta("low")
        rec["frames"][j]["seq"] -= 1
        test(f"seq_{j}", d=rec)
        rec = images.copy()
        rec[j] = rec[j - 1]
        test(f"repeat_{j}", photos=rec)
    rec = meta("low")
    rec["frames"][1]["ready_ms"] = float("nan")
    test("nan", d=rec)
    test("wrong_mount", d=meta("original"))
    return refused


def partial():
    *_, batch, _ = example("low")
    results = {}
    for f in (0.1, 0.25, 0.5, 1.0):
        angles = {
            "axes": (0, 90, 180, 270),
            "diagonal": (30, 60, 120, 150, 210, 240, 300, 330),
        }
        for key, directions in angles.items():
            count = 0
            accepted = []
            for n, rgb in enumerate(batch):
                v, u = np.nonzero(brass(rgb))
                for a in directions:
                    x = u * np.cos(np.deg2rad(a)) + v * np.sin(np.deg2rad(a))
                    if key == "axes":
                        x = np.rint(x)
                    mask = x <= x.min() + np.ptp(x) * f
                    img = rgb.copy()
                    img[v[mask], u[mask]] = 0
                    test = detect(img, LOW)
                    if test["accepted"]:
                        accepted.append([TIMES[n], a, test["phase"]])
                    count += 1
            results[key + "_" + str(round(f * 100))] = {
                "size": count,
                "accepted": accepted,
            }
    return results


def mixed(name, policy, mount):
    data = json.loads((OUT / (name + ".json")).read_text())
    ref, now = example(mount)[:2]
    cases = [
        row
        for row in data["trials"]
        if row["name"].startswith("new") and row["policy"] == policy
    ]
    rows = []
    with np.load(OUT / (name + ".npz")) as images:
        for row in cases:
            result = inspect(meta(mount), ref, now, images[entry(row["name"], policy)])
            yes = result["verified"]
            rows.append(
                {
                    "name": row["name"],
                    "accepted": yes,
                    "stable": row["stable"],
                    "success": row["success"],
                    "opened": row["status"] == "opened",
                    "pairs": result["pairs"],
                }
            )
    return {
        "size": len(rows),
        "accepted": sum(r["accepted"] for r in rows),
        "unstable_accepted": sum(r["accepted"] and not r["stable"] for r in rows),
        "changed": sum(r["accepted"] != r["opened"] for r in rows),
        "cases": rows,
    }


def record(check=False, kit_only=False):
    kit(check)
    if kit_only:
        return
    data = {
        "origin": "simulation",
        "metadata": "assumed 12 ms ready time",
        "negatives": faults(),
        "cropped": partial(),
        "low": mixed("low_trials", HOLD, "low"),
        "original": mixed("catch_trials", "advance", "original"),
    }
    if check:
        assert json.loads(REPORT.read_text()) == data
    else:
        REPORT.write_bytes(encode(data))
    print(
        "rejected",
        len(data["negatives"]),
        "edge masks",
        [(k, len(v["accepted"])) for k, v in data["cropped"].items()],
    )
    for key in FILES:
        print(key, {k: v for k, v in data[key].items() if k != "cases"})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    p.add_argument("--kit-only", action="store_true")
    record(**vars(p.parse_args()))
