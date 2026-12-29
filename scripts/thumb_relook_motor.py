"""An exposure used for regripping may also help choose a strike. Hold the library fixed."""

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import thumb_relook_cue as cue
from relook_policy import forest, infer
from thumb_pause_data import write_csv
from thumb_relook_audit import difference, rows
from thumb_relook_fit import archive, value
from thumb_relook_rust import MOTOR


def fit(folder):
    d = archive(folder, "train")
    models = {}
    for again, label in enumerate(("ordinary", "recovered")):
        if again:
            i = d["after_free"].astype(bool)
            ix = d["ix"][i]
            x, y = d["after"][i], d["regrasp"][i]
        else:
            ix = np.flatnonzero(d["flags"][:, 2].astype(bool) & d["available"])
            x, y = d["x"][ix], d["y"][ix]
        scores = value(y[:, 1:8])

        def train(z, target=scores):
            return forest(z, target, trees=12, depth=7, leaf=6)

        assert train(x) == cue.load(folder)[label]
        models[label] = {k: train(np.c_[x, d[k][ix]]) for k in ("first", "urgent")}
    text = json.dumps(models, separators=(",", ":"), allow_nan=False) + "\n"
    path = folder / "motor.json"
    if path.exists():
        assert path.read_text() == text
    else:
        path.write_text(text)
    return models


@lru_cache
def selector(folder, mode):
    if mode not in MOTOR:
        raise ValueError(mode)
    models = json.loads((folder / "motor.json").read_text())
    no_view = cue.load(folder)

    def flick(x, again, first, urgent):
        side = "recovered" if again else "ordinary"
        if mode == "first_motor":
            v = infer(models[side]["first"], np.r_[x, first])
        elif mode in ("early_motor", "gate_motor") and urgent is not None:
            v = infer(models[side]["urgent"], np.r_[x, urgent])
        else:
            v = infer(no_view[side], x)
        return 1 + int(v.argmax())

    return flick


def summarize(folder):
    controls = rows(folder, "cue_rust.csv")
    motor = rows(folder, "motor_rust.csv")
    out = {k: [] for k in ("1", "2", "4")}
    for cases, data, policies in (
        (cue.samples(), controls, cue.METHODS),
        (cue.samples(), motor, MOTOR),
    ):
        for (c, method), row in zip(
            ((c, m) for c in cases for m in policies), data, strict=True
        ):
            assert (row["policy"], int(row["seed"]), int(row["sub"])) == (
                method,
                c[0],
                c[3],
            )
            if method in MOTOR:
                assert 0 <= int(row["action"]) <= 7
                if row["status"] == "launched":
                    assert int(row["writes"]) == int(row["launch"]) + 1040
                    passed = all(
                        row[k] == "1"
                        for k in (
                            "clamped",
                            "restored",
                            "safe",
                            "turn",
                            "solo",
                            "stable",
                        )
                    ) and (row["regrip"] == "0" or row["again"] == "1")
                    assert row["outcome"] == ("success" if passed else "failure")
                else:
                    assert row["outcome"] == "unknown"
                assert int(row["ok"]) == int(row["outcome"] == "success")
            out[row["sub"]].append(row)
    for sub, data in out.items():
        groups = {
            m: [r for r in data if r["policy"] == m] for m in (*cue.METHODS, *MOTOR)
        }
        for unit in zip(*groups.values(), strict=True):
            g = {r["policy"]: r for r in unit}
            for m, original in zip(
                MOTOR, ("local", "local", "cue_all", "cue_ask"), strict=True
            ):
                for k in (
                    "seed",
                    "hold",
                    "reply",
                    "first",
                    "regrip",
                    "risk",
                    "stamp",
                    "used",
                    "launch",
                    "extra_x",
                    "extra_y",
                    "extra_angle",
                    "extra_width",
                ):
                    assert g[m][k] == g[original][k], (g[m]["seed"], m, k)
            target = g["early_motor" if g["gate_motor"]["used"] == "1" else "cue_blind"]
            assert all(g["gate_motor"][k] == target[k] for k in target if k != "policy")
            for m, b in (
                ("first_motor", "first_pad"),
                ("early_motor", "cue_all"),
                ("gate_motor", "cue_ask"),
                ("first_pad", "cue_blind"),
            ):
                left, right = g[m], g[b]
                if left["regrip"] == right["regrip"]:
                    if m == "first_pad":
                        assert left["action"] == right["action"]
                    for k in ("again", "restored", "dist_mm", "status"):
                        assert left[k] == right[k]
                    if left["action"] == right["action"]:
                        for k in ("degrees", "ok", "safe", "outcome"):
                            assert left[k] == right[k]
        for mode, base in (
            ("first_pad", "cue_blind"),
            ("first_motor", "first_pad"),
            ("early_motor", "cue_all"),
            ("gate_motor", "cue_ask"),
            ("first_motor", "cue_blind"),
            ("early_motor", "cue_blind"),
            ("gate_motor", "cue_blind"),
        ):
            a, b = groups[mode], groups[base]
            m, n = ([int(r["ok"]) for r in v] for v in (a, b))
            gain, loss, p = difference(m, n)
            yield {
                "sub": sub,
                "method": mode,
                "base": base,
                "n": len(a),
                "used_frames": sum(int(r["first"]) + int(r["used"]) for r in a),
                "regrip_changes": sum(
                    r["regrip"] != t["regrip"] for r, t in zip(a, b, strict=True)
                ),
                "flick_changes": sum(
                    r["action"] != t["action"] for r, t in zip(a, b, strict=True)
                ),
                "invalid": sum(r["restored"] == "0" for r in a),
                "limits": sum(r["safe"] == "0" for r in a),
                "unknown": sum(r["outcome"] == "unknown" for r in a),
                "ok": sum(m),
                "base_ok": sum(n),
                "gain": gain,
                "loss": loss,
                "p": p,
            }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--fit", action="store_true")
    p.add_argument("--run", action="store_true")
    p.add_argument("--jobs", type=int, default=4)
    args = p.parse_args()
    if args.fit:
        fit(args.folder)
    if args.run:
        cue.collect(args.folder, args.jobs, "motor", MOTOR)
    if args.run or not args.fit:
        write_csv(args.folder / "motor.csv", list(summarize(args.folder)))
