"""Export a small offline torque explorer, with traces checked against Glove."""

import csv
import json

import numpy as np
from glove_compact import checked_profile
from glove_control import Glove
from glove_cross import servo
from glove_digest import REPO, TARGET
from glove_hysteresis import nominal
from glove_isolation import OUT
from spin import HIGH, LOW

TEMPLATE = REPO / "research/elastic/curves.template"
OUTPUT = TARGET / "curves.html"


def encode_law(law, rows):
    # Preserve the piecewise-linear table exactly at all breakpoints, then
    # round torque to 1 micro-Newton metre. Coordinates are tenths of a degree.
    x = np.rint(
        np.rad2deg(law["q0"] + law["dq"] * np.arange(law["Nm"].shape[1])) * 10
    ).astype(int)
    assert np.all(np.diff(x) == 1)
    data = {}
    for col, j in enumerate(law["joints"]):
        t = law["Nm"][col]
        include = np.r_[0, np.flatnonzero(abs(np.diff(t, 2)) > 1e-12) + 1, len(t) - 1]
        values = np.rint(t[include] * 1e6).astype(int)
        assert np.max(abs(np.interp(x, x[include], values) * 1e-6 - t)) < 0.51e-6
        lo, hi = (
            np.ceil(np.rad2deg(LOW[j]) * 10 - 1e-5),
            np.floor(np.rad2deg(HIGH[j]) * 10 + 1e-5),
        )
        start = int(np.searchsorted(x, lo) - 1)
        end = int(np.searchsorted(x, hi) + 1)
        il, ir = np.searchsorted(include, [start, end])
        subset = slice(max(0, il - 1), ir + 1)
        knots = np.column_stack([x[include][subset], values[subset]]).ravel()
        if knots[0] > lo or knots[-2] < hi:
            raise ValueError("Missing travel")
        r = rows.get(int(j))
        value = {
            "t": knots.tolist(),
            "w": np.round(np.rad2deg(law["width"][:, col]) * 10, 8).tolist(),
            "h": np.round(law["plateau"][:, col] * 1e6, 6).tolist(),
            "model": r["model"] if r else "memory",
            "rms": round(float(r["rms_mNm"]), 4) if r else None,
        }
        data[int(j)] = value
    return data


def reference_trace(law, limits):
    # Touch both ends and revisit the same angles after short reversals.
    device = Glove(law)
    q = limits[:, 0].copy()
    device.torque(np.deg2rad(q * 0.1), np.zeros(22))
    width = np.rad2deg(law["width"]).max() * 20
    if np.any((limits[:, 1] - limits[:, 0])[law["joints"]] < width):
        raise ValueError("Insufficient conditioning travel")
    device.torque(np.deg2rad(limits[:, 1] * 0.1), np.zeros(22))
    trial = []
    for f in (0.0, 0.45, 0.44, 0.45, 1.0, 0.45, 0.47, 0.45):
        q = np.rint(limits[:, 0] + f * (limits[:, 1] - limits[:, 0]))
        tau = device.torque(np.deg2rad(q * 0.1), np.zeros(22))
        trial.append([q.astype(int).tolist(), np.round(1e6 * tau, 4).tolist()])
    return trial


def build():
    with (TARGET / "selection.csv").open() as f:
        selected = {
            (int(v["unit"]), int(v["axis"])): v
            for v in csv.DictReader(f)
            if v["chosen"] == "True"
        }
    limits = np.column_stack(
        (np.ceil(np.rad2deg(LOW) * 10 - 1e-5), np.floor(np.rad2deg(HIGH) * 10 + 1e-5))
    ).astype(int)
    arms = []
    for unit in range(-2, 18):
        if unit < 0:
            law = nominal("memory", 1.0) if unit == -2 else servo("memory")
            rows = {}
        else:
            law = checked_profile(OUT / f"mixed/unit_{unit:02}/chosen.npz")
            rows = {int(j): selected[unit, j] for j in law["joints"]}
        arms.append(
            {
                "name": (
                    "初版标称手"
                    if unit == -2
                    else "逐轴配力手"
                    if unit == -1
                    else f"标定手 {unit:02}"
                ),
                "laws": encode_law(law, rows),
                "test": reference_trace(law, limits),
            }
        )
    ids = json.loads((REPO / "deploy/spiral_edge/manifest.json").read_text())["joints"]
    report = json.loads((TARGET / "summary.json").read_text())
    scores = {
        tag: [
            [
                report[tag]["groups"][k + "_" + model]["movement_rms_deg"]["median"]
                for model in ("linear", "elastic", "memory")
            ]
            for k in ("straight", "curved", "weak", "rated", "strong", "friction")
        ]
        for tag in ("cross", "cross6")
    }
    hands = report["mixed"]["arms"]
    scores["mix"] = [
        [hands[m]["pass"], hands[m]["n"], hands[m]["movement_rms_deg"]["median"]]
        for m in ("nominal", "linear", "curve", "memory", "chosen")
    ]
    spec = {"limits": limits.tolist(), "names": ids, "sets": arms, "scores": scores}
    data = json.dumps(spec, allow_nan=False, ensure_ascii=False, separators=(",", ":"))
    template = TEMPLATE.read_text()
    assert template.count("DATA_PLACEHOLDER") == 1
    OUTPUT.write_text(template.replace("DATA_PLACEHOLDER", data))
    print(OUTPUT, OUTPUT.stat().st_size)


if __name__ == "__main__":
    build()
