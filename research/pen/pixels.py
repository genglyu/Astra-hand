"""Summarize optical comparisons without importing OpenGL or a simulator."""

import argparse
import hashlib
import json
from pathlib import Path

BACKENDS = ("mesa", "nvidia")
TURN = (
    "grips/nominal",
    "grips/random",
    "corner_spin/base",
    "corner_spin/guard",
    "probe/default",
    "probe/fused",
)
RUNS = (
    "desk",
    "stop",
    "pickup",
    "extensions",
    "guidance/predict",
    "guidance/last",
    "guidance/long",
    "guidance/loose",
    "guidance/fixed",
)


def read(path):
    return json.loads(path.read_text())


def compare(root, turn=False):
    if not __debug__:
        raise RuntimeError("Pixel checks require assertions")
    folder = root / "pixels/turn" if turn else root / "pixels"
    studies = TURN if turn else RUNS
    doc = {k: read(folder / (k + ".json")) for k in BACKENDS}
    assert all(set(item["cases"]) == set(studies) for item in doc.values())
    assert "Mesa" in doc["mesa"]["opengl"][0]
    assert "NVIDIA" in doc["nvidia"]["opengl"][0]
    result = {
        "archives": 0,
        "exposures_per_renderer": 0,
        "nonidentical_after_counterweight_reversal": 0,
        "opengl": {k: v["opengl"] for k, v in doc.items()},
        "source_sha256": {
            k: hashlib.sha256((folder / (k + ".json")).read_bytes()).hexdigest()
            for k in BACKENDS
        },
        "runs": {},
    }
    for name in studies:
        audit = read(root / name / "audit.json")
        hashes = {r["archive"]: r["sha256"] for r in audit["cases"]}
        result["archives"] += len(hashes)
        arms = {k: v["cases"][name] for k, v in doc.items()}
        assert all(set(arm) == set(hashes) for arm in arms.values())
        views = ["table"] + (["near"] if turn or name in ("desk", "stop") else [])
        out = {}
        for view in views:
            exact = {k: 0 for k in BACKENDS}
            errors = {k: [] for k in BACKENDS}
            matched, identical = 0, 0
            for file, sha in hashes.items():
                pair = {k: arm[file] for k, arm in arms.items()}
                assert all(row["archive_sha256"] == sha for row in pair.values())
                assert len({row[view]["exposure_ms"] for row in pair.values()}) == 1
                assert len({row[view]["rgb_sha256"] for row in pair.values()}) == 1
                hit = 0
                for backend, row in pair.items():
                    trial = row[view]
                    assert trial["ballast_only"] == {
                        "changed_pixels": 0,
                        "max": 0,
                        "mean_abs": 0.0,
                    }
                    identical += 1
                    agreement = trial["archive"]["changed_pixels"] == 0
                    assert agreement == (trial["archive"]["max"] == 0)
                    exact[backend] += agreement
                    errors[backend].append(trial["archive"]["mean_abs"])
                    hit += agreement
                matched += hit == 1
            result["exposures_per_renderer"] += len(hashes)
            out[view] = {
                "n": len(hashes),
                "exact_archived_rgb": exact,
                "matches_one_renderer": matched,
                "max_channel_mae": {k: max(e) for k, e in errors.items()},
                "same_pose_ballast_tests": identical,
            }
        result["runs"][name] = out
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("outputs/v5"))
    ap.add_argument("--out", type=Path)
    ap.add_argument("--turn", action="store_true")
    a = ap.parse_args()
    result = compare(a.root, a.turn)
    folder = a.root / "pixels/turn" if a.turn else a.root / "pixels"
    path = a.out or folder / "summary.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for run, views in result["runs"].items():
        for camera, m in views.items():
            print(run, camera, m["n"], m["exact_archived_rgb"])
