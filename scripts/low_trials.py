"""Check camera relocation under the original component and mixed perturbations.

Each quiet trial is also photographed from the tall mount AFTER simulation,
at the exact same six poses. These alternate frames never reach the controller.
"""

import argparse
import io
import json
from concurrent.futures import ProcessPoolExecutor
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from catch_trials import REPORT as CATCH
from catch_trials import new_cases
from magic_coin import CHAMFER, model
from magic_model import OUT
from peek_trials import conditions, entry, totals, trial, verify
from wrist_coin import locate, phase
from wrist_peek import LOW_NAME, fresh
from wrist_sensor import LOW, P, Reader

REPORT = OUT / "low_trials.json"
HOLD = "advance_low_hold"
PEEK = "advance_low"


def jobs():
    for name, opts in conditions():
        yield name, opts, HOLD
    for name, opts in new_cases():
        for key in (HOLD, PEEK):
            yield name, opts, key
    for fault in ("loss", "last"):
        yield fault, {}, HOLD


def alternate(poses, options):
    # Only the chamfer varies the shape in these trials. The render model has
    # the high mount physically present and the identical hand and coin poses.
    eye = Reader(model(True, wrist=True, bevel=options.get("bevel", CHAMFER)))
    try:
        return np.stack([eye.read(q) for q in poses])
    finally:
        eye.close()


def measure(rgb, origin, truth):
    found = []
    for frame in rgb:
        ev = locate(frame, origin=origin)
        found.append({"phase": phase(ev), **ev})

    def ok(i, goal):
        return fresh(rgb[i], rgb[i + 1], found[i], found[i + 1], goal)

    return {
        "pair": [ok(0, "pinch"), ok(2, "palm"), ok(4, "palm")],
        "error_mm": [
            float(np.linalg.norm(np.subtract(e["center_mm"], y)))
            if e["accepted"]
            else None
            for e, y in zip(found[-2:], truth, strict=True)
        ],
    }


def execute(job):
    row, samples = trial(job, compare_arm=True)
    key = entry(row["name"], row["policy"])
    if samples is None:
        return row, {}
    photos = {key: samples}
    if row["policy"] == HOLD and row["name"] not in ("loss", "last"):
        high = alternate(row["camera_poses"], row["options"])
        photos[key + "_upper"] = high
        row["fixed_pose"] = {
            label: measure(im, p, row["audit_mm"])
            for label, im, p in (("low", samples, LOW), ("high", high, P))
        }
    return row, photos


def optics(rows):
    fixed = [r for r in rows if "fixed_pose" in r]
    results = {"samples": len(fixed), "stable": sum(r["stable"] for r in fixed)}
    for key in ("high", "low"):
        valid = lambda r, key=key: (
            r["fixed_pose"][key]["pair"][0] and r["fixed_pose"][key]["pair"][2]
        )
        good = [r for r in fixed if valid(r)]
        errors = [x for r in good for x in r["fixed_pose"][key]["error_mm"]]
        results[key] = {
            "visible_pairs": [
                sum(r["fixed_pose"][key]["pair"][i] for r in fixed) for i in range(3)
            ],
            "confirmed": len(good),
            "unstable_confirmed": sum(not r["stable"] for r in good),
            "stable_withheld": sum(r["stable"] for r in fixed if not valid(r)),
            "median_error_mm": float(np.median(errors)) if errors else None,
            "max_error_mm": max(errors, default=None),
        }
    return results


def group(rows):
    n = len(conditions())
    old = rows[:n]
    paired = rows[n:-2]
    base = json.loads(CATCH.read_text())
    other = {(r["name"], r["policy"]): r for r in base["trials"]}
    results = {}
    for r, q in zip(paired[::2], paired[1::2], strict=True):
        assert r["name"] == q["name"] and r["options"] == q["options"]
        assert r.get("prefix_hash") == q.get("prefix_hash")
        if "decision" in r and r["decision"]["initial_pair"]:
            assert r["state_sha256"] == q["state_sha256"]
    for src, dst in (("advance_hold", HOLD), ("advance", HOLD), ("advance", PEEK)):
        rows2 = [r for r in paired if r["policy"] == dst]
        w = {"both": 0, "upper_only": 0, "lower_only": 0, "neither": 0}
        for r in rows2:
            a = other[r["name"], src]
            assert a["options"] == r["options"]
            w[
                ("neither", "upper_only", "lower_only", "both")[
                    int(bool(a.get("success"))) + 2 * int(bool(r.get("success")))
                ]
            ] += 1
        results[src + " vs " + dst] = w
    return {
        "retest": totals(old, (HOLD,))[HOLD],
        "retest_same_poses": optics(old),
        "mixed": totals(paired, (HOLD, PEEK)),
        "mixed_same_poses": optics(paired),
        "paired": results,
    }


def check(*, images=True):
    data = json.loads(REPORT.read_text())
    rows = data["trials"]
    assert data["origin"] == "simulation" and data["low_mm"] == LOW.tolist()
    assert [(r["name"], r["options"], r["policy"]) for r in rows] == list(jobs())
    assert (
        rows[0]["state_sha256"]
        == json.loads((OUT / (LOW_NAME + ".json")).read_text())["state_sha256"]
    )
    assert all(x["status"] == "withheld" and x["stable"] for x in rows[-2:])
    assert group(rows) == data["summary"]
    if images:
        with np.load(REPORT.with_suffix(".npz")) as photos:
            for r in rows:
                verify(r, photos)
                if "fixed_pose" in r:
                    key = entry(r["name"], r["policy"])
                    for camera, suffix, p in (("high", "_upper", P), ("low", "", LOW)):
                        assert (
                            measure(photos[key + suffix], p, r["audit_mm"])
                            == r["fixed_pose"][camera]
                        )
                    assert r["fixed_pose"]["low"]["pair"] == [
                        True,
                        r["decision"]["initial_pair"],
                        r["decision"]["second_pair"],
                    ]
    print(data["summary"], flush=True)


def run(workers):
    rows = []
    temp = REPORT.with_suffix(".part.npz")
    with (
        ZipFile(temp, "w", ZIP_DEFLATED, allowZip64=True) as z,
        ProcessPoolExecutor(workers) as pool,
    ):
        for row, photos in pool.map(execute, jobs(), buffersize=2 * workers):
            rows.append(row)
            for tag, frames in photos.items():
                buf = io.BytesIO()
                np.save(buf, frames, allow_pickle=False)
                z.writestr(tag + ".npy", buf.getvalue())
    temp.replace(REPORT.with_suffix(".npz"))
    data = {"origin": "simulation", "low_mm": LOW.tolist(), "trials": rows}
    data["summary"] = group(rows)
    REPORT.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    check()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    if args.check:
        check()
    else:
        run(args.workers)
