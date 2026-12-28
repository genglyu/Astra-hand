"""A fixed example, chosen by file order. Predictions precede all error scoring."""

import json
from pathlib import Path

import numpy as np
from calibrated import calibrated_model, gain
from confidence import current
from observer import LEADS, STEP, TIME, replay

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = ROOT / ".cache/vision/partial"
REPORT = ROOT / "reports/vision"
CLOCK = STEP * TIME


def make_trace(idx, mode):
    with np.load(SOURCE / f"{idx:04d}.npz") as z:
        meta = json.loads(str(z["meta"]))
        assert (meta["group"], meta["pair"], meta["sign"], meta["mode"]) == (
            "opposite",
            0,
            -1,
            mode,
        )
        model, params = calibrated_model()
        y = replay(
            model, z["q"][:1], z["u"][:1], z["strict"][:1].astype("f"), z["repeat"][:1]
        )
        y["width"] *= gain(params, CLOCK, y["age"])
        # The last three ticks cannot produce a full set of 20/40/80 ms predictions.
        use = CLOCK + max(LEADS) <= 3360
        by_step = np.full(len(TIME), -1)
        by_step[::2] = 0
        by_step[y["valid"][0]] = 1
        if mode != "strict":
            by_step[::2][np.isfinite(z["cue"][0]).all(-1)] = 2
        exposed = CLOCK - 20
        blocked = (exposed >= 20) & (exposed < 2640) & ((exposed - 20) % 480 < 200)
        data = {
            "age": y["age"][0, use].tolist(),
            "input": by_step[use].tolist(),
            "blocked": blocked[use].astype(int).tolist(),
            "passed": meta["rows"][0]["qualified"],
            "reasons": meta["rows"][0]["reasons"],
        }
        for j, h in enumerate(LEADS):
            pred = y["pose"][0, use, j]
            visible = current(y, h)[0, use]
            label = z["pose"][0, TIME[use] + h // STEP - 1]
            mm = np.linalg.norm(pred[:, :3] - label[:, :3], axis=-1)
            dot = np.sum(pred[:, 3:] * label[:, 3:], axis=1)
            deg = np.rad2deg(np.arccos(np.clip(dot, -1, 1)))
            data[str(h)] = {
                "mm": mm.astype(float).round(2).tolist(),
                "deg": deg.astype(float).round(2).tolist(),
                "show": visible.astype(int).tolist(),
            }
        return data


def main():
    diagram = [make_trace(i, m) for i, m in enumerate(("strict", "half", "triplet"))]
    template = (HERE / "trace.template").read_text()
    assert template.count("__DATA__") == 1
    data = json.dumps(diagram, separators=(",", ":"), allow_nan=False).replace(
        "<", "\\u003c"
    )
    REPORT.mkdir(parents=True, exist_ok=True)
    (REPORT / "trace.html").write_text(template.replace("__DATA__", data))


if __name__ == "__main__":
    main()
