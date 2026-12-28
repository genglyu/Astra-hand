"""Read-only audit of the v4 movie sources, action replay and physical totals."""

import json
import subprocess
from pathlib import Path

import numpy as np
from pen_judge import digest
from pen_protocol import checksum
from pen_retry import BAL, EDGE, RESTART, report, verify_row
from spring_bench import CUT
from toss_field import WEIGHT
from toss_hold import replay
from toss_lab import return_errors
from toss_policy import LEN, PRE

ROOT = Path(__file__).resolve().parents[2]
V4 = ROOT / "outputs/v4"
PEN = V4 / "pen"
REPORT = ROOT / "reports/vision"


def read(name):
    return json.loads((PEN / name).read_text())


def rows(name):
    return [json.loads(s) for s in (PEN / name).read_text().splitlines()]


def media(file):
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=codec_name,width,height,nb_frames,avg_frame_rate,duration",
        "-of",
        "json",
        str(file),
    ]
    info = json.loads(subprocess.check_output(cmd))["streams"][0]
    assert info["codec_name"] == "h264" and int(info["nb_frames"]) > 0
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            "-threads",
            "1",
            "-i",
            str(file),
            "-f",
            "null",
            "-",
        ],
        check=True,
    )
    return dict(info, sha256=checksum(file), file=str(file.relative_to(V4)))


def retry():
    expected = read("retry/metrics.json")
    plan = read("retry/protocol.json")
    weights = (EDGE, RESTART, BAL)
    assert all(checksum(p) == plan["weights"][p.stem] for p in weights)
    models = [dict(np.load(p)) for p in weights]
    recordings = read("retry_source.json")["recordings"]
    seen = 0
    for key in ("carry", "forget"):
        items = rows(f"retry/{key}/results.jsonl")
        scores = report(items)
        assert all(expected[key][k] == score for k, score in scores.items())
        assert len(items) == 240 and expected[key]["verified_attempts"] == 720
        with np.load(PEN / f"retry/{key}/records.npz") as z:
            raw = dict(z)
        for j, row in enumerate(items):
            cmd = verify_row(*models, row, {k: value[j] for k, value in raw.items()})
            if key == "carry":
                for sel in recordings:
                    if all(sel[k] == row[k] for k in ("group", "pair", "sign")):
                        assert [a["qualified"] for a in row["attempts"]] == sel[
                            "qualified"
                        ]
                        assert digest(cmd) == sel["hash"]
                        seen += 1
    assert seen == len(recordings) == 2
    return expected


def films():
    evidence = {}
    for name in ("spin", "grip", "hop"):
        source = read(f"{name}_source.json")
        test = "mini" if name == "hop" else "test"
        model = ROOT / "models/pen_hop.npz" if name == "hop" else EDGE
        assert source["model"] == checksum(model)
        records = rows(test + "/adaptive/results.jsonl")
        assert all(item in records for pair in source["rows"] for item in pair)
        evidence[name] = [
            source["group"],
            source["pair"],
            [[r["success"] for r in v] for v in source["rows"]],
        ]
    source = read("endurance_source.json")
    records = rows("steady/opposite.jsonl")
    assert all(r in records for r in source["trajectories"])
    passed = np.array([r["success"] for r in records])
    steady = read("steady/metrics.json")["opposite"]
    assert passed.sum() == steady["success"]
    assert passed.reshape(-1, 2).all(1).sum() == steady["both"]
    evidence["endurance"] = steady
    evidence["retry"] = retry()
    source = read("repeat_source.json")
    for item in source["recordings"]:
        assert item["checksum"] == checksum(PEN / item["path"])
    evidence["repeat"] = [r["path"] for r in source["recordings"]]
    evidence["landing"] = []
    for v in read("landing_source.json")["examples"]:
        group = read(f"landing/{v['test']}/rows.json")["records"]
        item = next(
            r
            for r in group
            if all(v[k] == r[k] for k in ("group", "pair", "z", "seed"))
        )
        assert (
            item["action_hash"] == v["command_hash"]
            and item["throws"][0] == v["sample"]
        )
        assert v["all_home"] == all(r["home"] for r in item["throws"])
        evidence["landing"].append([v["test"], v["pair"], item["sign"], v["all_home"]])
    src = read("occlusion_source.json")
    path = PEN / "toss_endurance/partial/opposite_-1.npz"
    assert src["driver"] == checksum(WEIGHT) and src["record"] == checksum(path)
    row = read("toss_endurance/partial/rows.json")["records"][0]
    with np.load(path) as d:
        cmd = replay(dict(np.load(WEIGHT)), d["rgb"], d["encoders"], delay=True)
        assert np.array_equal(cmd, d["commands"])
        assert src["commands"] == digest(cmd) == row["action_hash"]
        np.testing.assert_array_equal(
            np.isfinite(d["pixels"]).all((-1, -2)), src["sensor_accepted"]
        )
        dist, angle = return_errors(d["qpos"][PRE], d["qpos"][PRE + LEN :: LEN])
    for value, label in ((dist, "distance_mm"), (angle, "angle_deg")):
        np.testing.assert_allclose(value, src[label], atol=1e-9)
        np.testing.assert_allclose(value, [r[label] for r in row["throws"]], atol=1e-9)
    assert all(r["home"] for r in row["throws"]) == src["all_home"]
    evidence["occlusion"] = [len(row["throws"]), src["all_home"]]
    evidence["toss"] = {}
    for key in ("recovery", "recovery_high"):
        records = [
            r for r in read(f"{key}/result.json")["records"] if r["mode"] == "adaptive"
        ]
        for sign in (-1, 1):
            r = next(
                r
                for r in records
                if r["group"] == "opposite" and r["pair"] == 0 and r["z"][1] * sign > 0
            )
            with np.load(PEN / f"{key}/opposite_0_{sign:+d}.npz") as z:
                p = z["qpos"]
                np.testing.assert_allclose(
                    return_errors(p[PRE], p[-1]),
                    [r["return_mm"], r["return_angle_deg"]],
                )
        evidence["toss"][key] = [len(records), sum(r["retrieved"] for r in records)]
    evidence["spring"] = {}
    bench = read("../spring/bench.json")
    for name in ("original_off", "assisted_off", "stronger_off"):
        v = bench[name]
        assert v["power_cut"] and v["hold_s"] == 30 and v["mass_kg"] == 0.18
        with np.load(V4 / "spring" / (name + ".npz")) as z:
            end = int(z["release_ms"])
            assert end == CUT + 30000 and not z["torques"][CUT:end].any()
            p = z["qpos"][CUT : end + 1, 22:25] * 1000
            drift = np.linalg.norm(p - p[:1], axis=1)
            loss = np.flatnonzero((drift >= 10) | (p[:, 1] <= -40))
            assert v["max_drift_mm"] == float(drift.max())
            assert v["exit_10mm_s"] == (float(loss[0] * 0.001) if len(loss) else None)
        evidence["spring"][name] = [v["held"], v["exit_10mm_s"], v["max_drift_mm"]]
    return evidence


def field():
    summary = {}
    for name in ("field", "field_sweep", "channels", "toss_endurance"):
        metrics = read(name + "/metrics.json")
        summary[name] = {}
        for mode, v in metrics.items():
            records = read(f"{name}/{mode}/rows.json")["records"]
            assert len(records) == v["all"]["count"] == 240
            success = np.array([[t["home"] for t in row["throws"]] for row in records])
            passed = np.logical_and.accumulate(success, axis=1)
            assert passed.sum(0).tolist() == v["all"]["home_consecutive"]
            assert (
                passed.reshape(120, 2, -1).all(1).sum(0).tolist()
                == v["all"]["home_both"]
            )
            summary[name][mode] = {
                k: v["all"][k][-1]
                for k in (
                    "home_consecutive",
                    "home_both",
                    "retrieved_consecutive",
                    "toss_consecutive",
                )
            }
    return summary


def main():
    result = {"source_checks": films(), "return_totals": field()}
    movies = result["decoded"] = {}
    for name in result["source_checks"]:
        folder = "spring" if name == "spring" else "pen"
        path = V4 / folder / f"{name}.mp4"
        print("Decoding", path.relative_to(V4), flush=True)
        movies[name] = media(path)
        doc = PEN / (name + "_source.json")
        if doc.exists():
            movies[name]["source_sha256"] = checksum(doc)
    assert len(movies) == 10
    REPORT.mkdir(parents=True, exist_ok=True)
    (REPORT / "v4.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
