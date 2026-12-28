"""Independent paired tests of the card exchange and its appearance from a fixed seat."""

import argparse
import json
import multiprocessing as mp

import numpy as np
from snap import OUT
from snap_play import CONTROL, material, play

KEYS = (
    "motion",
    "visual_and_motion",
    "old_vs_new_pct",
    "new_visible_pct",
    "change_ms",
    "span_mm",
    "retract_mm",
    "card_overlap_mm",
    "peak_normal_n",
    "initial_overlap_mm",
)
ARMS = ("before", "stable", "after")


def start():
    global CONTROLS, MODEL
    CONTROLS = []
    for f in [
        CONTROL.with_name("snap_before.npz"),
        CONTROL.with_name("snap_stage.npz"),
        CONTROL,
    ]:
        with np.load(f) as z:
            CONTROLS.append(dict(z))
    for k in CONTROLS[0]:
        if k not in ("eye", "cmd"):
            for item in CONTROLS[1:]:
                np.testing.assert_array_equal(CONTROLS[0][k], item[k])
    np.testing.assert_array_equal(CONTROLS[1]["eye"], CONTROLS[2]["eye"])
    MODEL = material(CONTROLS[-1])


def evaluate(row):
    values = []
    for a in CONTROLS:
        q = a["q"].copy()
        for j in (22, 29):
            q[j : j + 3] += 0.001 * row @ a["R"][:, :2].T
        r, _ = play({**a, "q": q}, m=MODEL)
        m = r.get("audience", {})
        values.append(
            [
                r["motion_passed"],
                r["passed"],
                m.get("old_including_edge_vs_new_after_pct", np.nan),
                m.get("new_visible_pct", np.nan),
                m.get("transition_ms", np.nan),
                max(r["span_last500_mm"]),
                r["ending_retraction_mm"],
                r["max_card_sat_overlap_mm"],
                r["normal_n_peak"],
                r["initial_overlap_mm"],
            ]
        )
    return values


def bench(n, jobs, seed, amp):
    offsets = np.random.default_rng(seed).uniform(-amp, amp, size=(n, 2))
    with mp.get_context("spawn").Pool(jobs, initializer=start) as pool:
        data = []
        for result in pool.imap(evaluate, offsets):
            data.append(result)
            if len(data) % 16 == 0:
                print(len(data), np.array(data)[:, :, :2].sum(0).ravel(), flush=True)
    a = np.asarray(data)
    out = {"seed": seed, "n": n, "halfwidth_mm": amp, "columns": KEYS, "order": ARMS}
    for k, name in enumerate(ARMS):
        accept = a[:, k, 0] > 0
        out[name] = {
            "motion": int(accept.sum()),
            "motion_and_audience": int(a[:, k, 1].sum()),
            "max_initial_overlap_mm": float(a[:, k, -1].max()),
            "median_old_pct_when_held": float(np.median(a[accept, k, 2]))
            if accept.any()
            else None,
            "median_change_ms_when_held": float(np.median(a[accept, k, 4]))
            if accept.any()
            else None,
        }
    for k, name in enumerate(KEYS[:2]):
        delta = a[:, -1, k] - a[:, 0, k]
        out[name + "_delta"] = {
            "improved": int((delta > 0).sum()),
            "worse": int((delta < 0).sum()),
            "net_pct": float(100 * delta.mean()),
            "paired_bootstrap95": (
                np.percentile(
                    np.random.default_rng(seed + 71).choice(delta, (10000, n)).mean(1),
                    [2.5, 97.5],
                )
                * 100
            ).tolist(),
        }
    np.savez_compressed(
        OUT / "pairs.npz", offset_mm=offsets, stats=a, arms=ARMS, columns=KEYS
    )
    (OUT / "pairs.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=7)
    p.add_argument("--n", type=int, default=128)
    p.add_argument("--seed", type=int, default=172953)
    p.add_argument("--amp", type=float, default=0.2)
    a = p.parse_args()
    bench(a.n, a.jobs, a.seed, a.amp)
