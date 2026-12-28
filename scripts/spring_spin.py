"""Effect of adding passive flexors to the fixed open-aperture spin controller."""

import argparse
import json
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from hand import ROOT
from pen_judge import Trial
from pen_lab import xml
from pen_protocol import cases
from spring_bench import OUT, profile, servo
from spring_hand import install

CONFIGS = {
    "stock": (0.0, 0.0),
    "default_unaware": (1.0, 0.0),
    "default_feedforward": (1.0, 1.0),
    "weak_feedforward": (0.35, 1.0),
}


def hand(gain):
    root = install(xml(), profile(gain))
    m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    return m, servo(m, profile(gain))


def run(n, seed, configs=CONFIGS, path=OUT / "spin.json"):
    plan = cases(seed, {"opposite": n, "mixed": n})
    weights = dict(np.load(ROOT / "models/pen_open.npz"))
    data = {}
    rig = None
    try:
        for name, (gain, amount) in configs.items():
            m, ctrl = hand(gain)
            engine = Trial(weights, rig=rig, model=m)
            rows = []
            for scene in plan:
                for sign in (-1, 1):
                    z = scene["z"].copy()
                    z[1] *= sign
                    prior = None
                    cases3 = []
                    for i in range(3):
                        clips = [0]

                        def adjust(u, d, amount=amount, ctrl=ctrl, clips=clips):
                            # Optimistic servo compensation using sampled joint velocity.
                            command, count = ctrl.adjust(
                                u, d.qpos[:22], d.qvel[:22], amount
                            )
                            clips[0] += count
                            return command

                        score, _ = engine.run(
                            z,
                            np.asarray(scene["x"][i]),
                            scene["seeds"][i],
                            prior,
                            controller=adjust if amount else None,
                        )
                        rig = engine.rig
                        prior = score["memory_out"]
                        cases3.append(
                            {
                                "ok": score["success"],
                                "turns": score["turns"],
                                "reason": score["reasons"][:1],
                                "clipped": int(clips[0]),
                                "memory_mm": prior,
                                "speed": score["peak_speed_ratio"],
                                "tau_sq": score["torque_sq_integral"],
                            }
                        )
                    rows.append(
                        {
                            "group": scene["group"],
                            "pair": scene["pair"],
                            "sign": sign,
                            "trials": cases3,
                        }
                    )
            complete = np.array([[v["ok"] for v in row["trials"]] for row in rows])
            data[name] = {
                "gain": gain,
                "feedforward": amount,
                "cases": len(rows),
                "per_attempt": complete.sum(0).tolist(),
                "within": np.logical_or.accumulate(complete, axis=1).sum(0).tolist(),
                "mean_saturations": float(
                    np.mean([v["clipped"] for row in rows for v in row["trials"]])
                ),
                "rows": rows,
            }
            print(
                name, data[name]["within"], data[name]["mean_saturations"], flush=True
            )
    finally:
        if rig is not None:
            rig.close()
    path.write_text(
        json.dumps({"seed": seed, "groups": data}, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pairs", type=int, default=16)
    ap.add_argument("--seed", type=int, default=2466942)
    opt = ap.parse_args()
    run(opt.pairs, opt.seed)
