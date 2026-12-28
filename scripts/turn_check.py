"""Test the compact short-horizon observer on unseen full-body sensor sequences.

Only labeled data after an episode can be used to compute the following errors.
"""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
from hand import ROOT
from pen_protocol import checksum, dump
from turn_bank import measured
from turn_sense import (
    FORWARD,
    REVISE,
    STEP,
    STEPS,
    Horizon,
    decision,
    decode,
    summarize,
)
from turn_train import replay, signals


def angles(p):
    return np.arctan2(-p[..., 4], p[..., 3:6] @ FORWARD)


def error(predicted, sample, selected):
    true = sample["pose"][selected]
    guess = predicted[selected]
    if not len(guess):
        return None
    distance = np.linalg.norm(guess[:, :3] - true[:, :3], axis=-1)
    direction = np.rad2deg(
        np.arccos(np.clip((guess[:, 3:6] * true[:, 3:6]).sum(1), -1.0, 1.0))
    )
    delta = angles(true) - angles(guess)
    phase = abs(np.rad2deg(np.arctan2(np.sin(delta), np.cos(delta))))
    return {
        "n": len(true),
        "center_mm": np.round(
            [np.mean(distance), np.median(distance), np.quantile(distance, 0.9)], 5
        ).tolist(),
        "direction_deg": np.round(
            [np.mean(direction), np.median(direction), np.quantile(direction, 0.9)], 5
        ).tolist(),
        "phase_deg": np.round(
            [np.mean(phase), np.median(phase), np.quantile(phase, 0.9)], 5
        ).tolist(),
    }


def classify(truth, keep):
    n = int(np.sum(keep))
    tp = int(np.sum(truth & keep))
    return {
        "total": len(truth),
        "passed": int(truth.sum()),
        "declared": n,
        "true": tp,
        "false": n - tp,
        "missed": int(np.sum(truth & ~keep)),
        "precision": tp / max(1, n),
        "recall": tp / max(1, int(truth.sum())),
    }


def verify(net, data, guess, index):
    ctrl = Horizon(net, bool(data["repeat"][index]))
    for i in range(STEPS):
        q = np.r_[np.zeros(13), data["q"][index, i]]
        u = np.r_[np.zeros(13), data["u"][index, i]]
        px = None if i % 2 else data["px"][index, i // 2].reshape(2, 2)
        ctrl.predict(i * STEP, q, u, px, data["d"][index, int(i >= REVISE)])
    np.testing.assert_allclose(
        guess[index], np.array(ctrl.live), atol=0.0003, rtol=1.0e-4
    )
    return ctrl.report()


def inspect(model, data, hold):
    t = np.arange(STEPS) * STEP
    current = np.repeat(np.isfinite(data["px"]).all(-1), 2, axis=1)
    # The same observation at the given clock with all previous images masked.
    seen = signals(model, data)
    y = decode(model, np.arange(STEPS), replay(model, seen))
    z = decode(model, np.arange(STEPS), replay(model, signals(model, data, True)))
    for i in range(min(4, len(y))):
        verify(model, data, y, i)
    baseline = np.broadcast_to(model["baseline"], y.shape[:2] + (8,))
    under = data["near"] & (t >= 240) & (t < 2640)
    approved = summarize(y, np.isfinite(data["px"]).all(-1))
    keep = decision(model, approved) & hold
    truth = data["success"][:, -1].astype(bool)
    stable = hold & (approved["readable"] >= int(model["require_frames"]))
    quiet = np.r_[np.zeros(1, bool), np.ones(STEPS - 1, bool)]
    lost = ~current & ~np.roll(current, 2, axis=1) & ~np.roll(current, 4, axis=1)
    observed = under & current
    # Unlimited precision 40 ms-old axis, only a scale reference for the
    # amount of motion. It is never an input to the observer.
    compare = np.roll(data["pose"], 2, axis=1)
    kinds = {
        "all_moving": under,
        "passed": under & truth[:, None],
        "no_recent_frame": under & lost,
        "visible": observed,
        "brake": data["near"] & (t >= 2640) & quiet,
    }
    results = {
        g: {
            k: error(guess, data, valid)
            for k, guess in [
                ("template", baseline),
                ("forecast", y),
                ("blind", z),
                ("old_40ms_truth", compare),
            ]
        }
        for g, valid in kinds.items()
    }
    motion = (t >= 240) & (t < 2640)
    records = {
        "counts": {
            "trials": len(y),
            "near": int(under.sum()),
            "moving_total": int(motion.sum() * len(y)),
            "visible": float(current.mean()),
        },
        "precision": {
            "retained": classify(truth, hold),
            "retained_and_rgb": classify(truth, stable),
            "sensor_stop": classify(truth, keep),
        },
        "errors": results,
    }
    return records, approved, keep, y


def main(o):
    net = dict(np.load(o.model))
    files = sorted((o.src / "samples").glob("*.npz"))
    if not files:
        raise FileNotFoundError("Run desk_trial with --samples")
    start = monotonic()
    data = measured(files)
    hold = []
    for path in files:
        with np.load(path) as z:
            hold.append(bool(z["sensor_retained"]))
    report, values, approved, y = inspect(net, data, np.asarray(hold))
    report.update(
        model=checksum(o.model), horizon_ms=20, statistics=["mean", "median", "p90"]
    )
    rows = [json.loads(x) for x in (o.src / "results.jsonl").read_text().splitlines()]
    by_id = {r["id"]: r for r in rows}
    events = []
    for j, f in enumerate(files):
        k, i = map(int, f.stem.split("_"))
        r = by_id[k]
        assert r["spin"][i]["success"] == bool(data["success"][j, -1])
        item = {key: float(arr[j]) for key, arr in values.items()}
        e = [e for e in r["events"] if e["state"] == "spin"][i]
        if "forecast" in e:
            for key, x in item.items():
                if key == "readable":
                    assert int(x) == int(e["forecast"][key])
                else:
                    np.testing.assert_allclose(
                        x, e["forecast"][key], atol=0.01, rtol=0.001
                    )
        events.append(
            dict(
                id=k,
                attempt=i + 1,
                group=r["case"]["group"],
                pair=r["case"]["pair"],
                **item,
                retained=hold[j],
                approved=bool(approved[j]),
                passed=bool(data["success"][j, -1]),
                prefix_safe=r["spin"][i]["prefix_safe"],
            )
        )
    o.out.mkdir(parents=True, exist_ok=True)
    dump(o.out / "metrics.json", report)
    (o.out / "estimates.jsonl").write_text(
        "".join(json.dumps(e, allow_nan=False) + "\n" for e in events)
    )
    np.savez_compressed(
        o.out / "forecasts.npz",
        t_plus_20=y.astype("f"),
        trial=np.array([f.stem for f in files]),
    )
    print(
        round(monotonic() - start, 2), report["counts"], report["precision"], flush=True
    )
    print(report["errors"]["all_moving"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, default=ROOT / "models/turn_sense.npz")
    p.add_argument("--src", type=Path, default=ROOT / "outputs/v5/desk")
    p.add_argument("--out", type=Path, default=ROOT / "outputs/v5/forecast")
    main(p.parse_args())
