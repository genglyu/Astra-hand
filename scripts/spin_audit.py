"""Nominal motor comparison. Verify exact agreement with fallback during total occlusion."""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
import argparse
import json

import numpy as np
from spin import DIR, PLACEMENTS
from spin_run import Engine, cases, config, save


def evaluate(folder, record=False, feedback=False):
    result = {}
    if feedback:
        from spin_stop import PATH
    for g, h in [(2, 100)] if feedback else [(0, 16), (2, 100)]:
        name = "feedback" if feedback else PLACEMENTS[g]
        net = dict(np.load(PATH if feedback else config(g)))
        sim = Engine(net, vision=True)
        try:
            desc = {}
            refs = {}
            for key in ("clock", "fixed", "blackout", "reversed", "clear"):
                mode = key if key in ("clock", "fixed") else "camera"
                scene = key if mode == "camera" else "clear"
                r, d = sim.run(
                    cases(1, 87152, True)[0],
                    h,
                    mode,
                    scene,
                    87152,
                    save_frames=(key == "clear"),
                )
                if key == "clock":
                    refs = d
                if key in ("blackout", "reversed"):
                    for col in ("ctrl", "action", "qpos"):
                        np.testing.assert_array_equal(refs[col], d[col])
                    assert r["accepted_frames"] == 0
                if key == "clear" and record:
                    assert r["passed"]
                    if (folder / f"{name}.npz").exists():
                        with np.load(folder / f"{name}.npz") as prev:
                            for col in ("ctrl", "action", "qpos", "frames"):
                                np.testing.assert_array_equal(d[col], prev[col])
                    save(r, d, folder / name)
                desc[key] = {
                    k: r[k]
                    for k in (
                        "valid_turns",
                        "net_turns",
                        "passed",
                        "corrections",
                        "accepted_frames",
                        "hold_span_mm",
                        "contact_pct",
                    )
                }
                print(g, key, desc[key], flush=True)
            result[name] = desc
        finally:
            sim.close()
    (folder / ("feedback_ablations.json" if feedback else "ablations.json")).write_text(
        json.dumps(result, indent=2) + "\n"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--feedback", action="store_true")
    opt = ap.parse_args()
    evaluate(DIR, opt.record, opt.feedback)
