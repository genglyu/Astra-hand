"""Build a portable, image-only + encoder replay kit. No physics data as inputs."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
from hand import ROOT
from hand_runtime import FORECAST, INPUTS
from pass_path import CENTER, FIRM, NORMAL
from pass_policy import END, LAG, PROBE
from pen_lab import U0
from pen_protocol import checksum, dump
from pick_world import MOTORS, OUT
from table_track import DELAY

RUNTIME = (
    "hand_stack",
    "hand_reflex",
    "pinch_policy",
    "table_track",
    "table_vision",
    "spin_camera",
    "pass_policy",
    "pass_fast",
    "pass_cycle",
    "pulse_policy",
    "pen_policy",
    "pen_again",
    "pen_balance",
    "pen_response",
    "pen_condition",
    "hand_runtime",
    "turn_sense",
)
MEDIA = ROOT / "deploy/hand_edge"


def load(row, src):
    c = row["case"]
    file = src / (c["group"] + f"_{c['pair']}_{c['sign']:+d}.npz")
    return np.load(file, allow_pickle=False)


def build_inputs(row, z):
    events = row["events"]
    spins = [s for s in events if s["state"] == "spin"]
    assert (
        spins
        and spins[0]["probe_ms"] == PROBE
        and all(e["probe_ms"] == 0 for e in spins[1:])
    )
    assert not row["binary"]
    chosen = [e for e in events if e["state"] == "approach" and e["t"] < spins[0]["t"]][
        -1
    ]
    passed = [e for e in events if e["state"] == "transfer" and e["t"] < spins[0]["t"]][
        -1
    ]
    held = passed["t"]
    s = chosen["t"]
    lock = chosen["servo"]["lock_at"]
    assert (
        chosen["servo"]["target_period_ms"] == 8
        if "target_period_ms" in chosen["servo"]
        else True
    )
    snapshot = np.flatnonzero(z["camera_t"] == s)
    assert len(snapshot) == 1
    windows = z["windows"]
    mask = (windows[:, 0] >= s + DELAY) & (windows[:, 0] < lock)
    tab = z["servo"]
    steps = tab[(tab[:, 0] >= s + DELAY) & (tab[:, 0] < lock)]
    a, b = MOTORS[1 - passed["side"]], MOTORS[passed["side"]]
    enc = z["encoders"]
    exp = z["close_t"]
    let = passed["let_go"]
    grip = let - passed["tighten_ms"]
    permit = (exp >= grip) & (exp + LAG <= let)
    begin = spins[0]["t"]
    end = begin + PROBE + END * len(spins)
    photo = (exp >= begin - LAG) & (exp + LAG < end)
    assert end <= len(enc)
    rgb = z["close_rgb"]
    # dq(t) was read just before packet t. The audit saves velocity after
    # each packet, hence the one-tick shift. Only the final 40 ms of each
    # brake use this encoder speed channel.
    ticks = (
        begin + PROBE + np.arange(1, len(spins) + 1)[:, None] * END + np.arange(-40, 0)
    )
    samples = {
        "calibration": row["case"]["rgb_error"],
        "grip": chosen["shape"],
        "length": lock - s,
        "direction": passed["direction"],
        "wide": z["rgb"][snapshot[0]],
        "crop": z["roi"][mask],
        "picking": enc[lock:held][:, a],
        "receiver": enc[grip : let + 1][:, b],
        "clamp_exp": exp[permit] - grip,
        "clamp_rgb": rgb[permit],
        "turn_exp": exp[photo] - begin,
        "turn_rgb": rgb[photo],
        "turning": enc[begin:end][:, b],
        "brake_dq": z["v"][ticks - 1][:, :, b],
    }
    assert set(samples) == INPUTS
    requests = z["demand"]
    if row["case"].get("perturb") != "hardware":
        slot = passed["side"] * 22
        np.testing.assert_allclose(
            z["u"][ticks - 1][:, :, slot : slot + 22],
            requests[ticks - 1][:, :, b],
            rtol=0,
            atol=1e-12,
        )
    reference = {
        "windows": windows[mask, 1:],
        "table": steps[:, np.r_[2, 3, 5:11]],
        "pick": requests[lock:held][:, a],
        "confidence": z["edges"][lock:held],
        "permission": let - grip,
        "turn": requests[begin:end][:, b],
        "estimates": np.array([[e["before"], e["after"]] for e in spins]),
        "decisions": np.array(
            [
                [
                    *[e["forecast"][name] for name in FORECAST],
                    *e["brake_load_mrad"],
                    e["brake_speed"],
                    e["retained"],
                    e["retained"] and e["forecast"]["approved"],
                ]
                for e in spins
            ]
        ),
    }
    return samples, reference


def export(o):
    cfg = json.loads((o.src / "protocol.json").read_text())
    assert cfg["pick"] == checksum(o.pick) and cfg["actor"] == checksum(o.actor)
    assert cfg["observer"] == checksum(o.observer)
    assert (
        cfg.get("policy", "adaptive") == "adaptive" and cfg.get("guidance") == "predict"
    )
    rows = [json.loads(w) for w in (o.src / "results.jsonl").read_text().splitlines()]
    folder = o.folder
    folder.mkdir(parents=True, exist_ok=True)
    if folder.resolve() != MEDIA.resolve() and (MEDIA / "README.md").is_file():
        shutil.copyfile(MEDIA / "README.md", folder / "README.md")
    for name in RUNTIME:
        shutil.copyfile(ROOT / "scripts" / (name + ".py"), folder / (name + ".py"))
    # The camera calibration is sufficient. Exclude every rendering routine.
    calibration = (ROOT / "scripts/optics.py").read_text().split("COLORS =")[0]
    (folder / "optics.py").write_text(calibration.rstrip() + "\n")
    geom = ROOT / "models/table_grips.npz"
    for source, target in [
        (o.actor, "actor"),
        (o.pick, "pinch"),
        (geom, "geometry"),
        (o.observer, "observer"),
    ]:
        shutil.copyfile(source, folder / (target + ".npz"))
    np.savez_compressed(
        folder / "cal.npz", firm=FIRM, center=CENTER, normal=NORMAL, probe=U0
    )
    names = []
    for j, sign in enumerate([-1, 1]):
        r = next(
            r
            for r in rows
            if r["case"]["pair"] == o.pair
            and r["case"]["sign"] == sign
            and r["case"]["group"] == o.group
        )
        with load(r, o.src) as z:
            obs, expected = build_inputs(r, z)
        np.savez_compressed(folder / f"sensors_{j}.npz", **obs)
        np.savez_compressed(folder / f"expected_{j}.npz", **expected)
        names.append(r["id"])
    names_files = sorted(p for p in folder.iterdir() if p.suffix in (".py", ".npz"))
    dump(
        folder / "contract.json",
        {
            "examples": names,
            "inputs": sorted(INPUTS),
            "decisions": [
                *FORECAST,
                "ring_load_mrad",
                "pinky_load_mrad",
                "brake_speed_rad_s",
                "retained",
                "may_stop",
            ],
            "experiment": o.src.name,
            "rates": {
                "encoder_ms": 1,
                "table_ms": 32,
                "table_latency_ms": 24,
                "palm_ms": 40,
                "palm_latency_ms": 20,
            },
            "order": "22 Wave 01 firmware joint angles of the relevant hand in radians.",
            "raw": "uint8 HWC, overhead 1536x1024, cropped 320x320, exchange and spin 480x360",
            "sha256": {p.name: checksum(p) for p in names_files},
        },
    )
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        PYTHONPATH="",
        PYTHONDONTWRITEBYTECODE="1",
    )
    subprocess.run(
        [
            sys.executable,
            "hand_runtime.py",
            "--save",
            "replay.json",
            "--repeat",
            str(o.repeat),
        ],
        cwd=folder,
        env=env,
        check=True,
    )
    with zipfile.ZipFile(
        folder.parent / (folder.name + ".zip"), "w", compression=zipfile.ZIP_DEFLATED
    ) as f:
        for p in sorted(folder.iterdir()):
            if p.suffix in (".py", ".json", ".npz", ".md"):
                f.write(p, folder.name + "/" + p.name)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--src", type=Path, default=OUT / "desk")
    p.add_argument("--actor", type=Path, default=ROOT / "models/desk_spin.npz")
    p.add_argument("--pick", type=Path, default=ROOT / "models/pinch.npz")
    p.add_argument("--observer", type=Path, default=ROOT / "models/turn_sense.npz")
    p.add_argument("--group", default="opposite")
    p.add_argument("--pair", type=int, default=0)
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--folder", type=Path, default=MEDIA)
    export(p.parse_args())
