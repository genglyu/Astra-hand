"""Calibrate a separate passive torque table for each joint from bench sweeps.

Offline only. No hand simulator, driver or access to the evaluated plant.
Inputs are a signed, time-aligned assistance torque and measured kinematics.
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import nnls

FIELDS = ("axis", "split", "sweep", "time_s", "angle_deg", "speed_deg_s", "assist_Nm")
WIDTHS = np.deg2rad([0.4, 1.0, 2.5, 5.5])
GRID = np.deg2rad(np.arange(-320, 1131) * 0.1)
NSEG = 12
KINDS = ("linear", "curve", "memory")


def read(path, *, select=False):
    splits = ("fit", "select", "test") if select else ("fit", "test")
    raw = defaultdict(list)
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not set(FIELDS).issubset(reader.fieldnames or ()):
            raise ValueError("Missing columns: " + ", ".join(FIELDS))
        for row in reader:
            j, part, name = int(row["axis"]), row["split"], row["sweep"]
            if part not in splits or j not in range(22) or not name:
                raise ValueError(f"Invalid scan label on row {reader.line_num}")
            raw[j, part, name].append([float(row[k]) for k in FIELDS[3:]])
    if not raw:
        raise ValueError("At least one axis is required")
    result = defaultdict(lambda: {tag: [] for tag in splits})
    for (j, part, name), samples in raw.items():
        if any((j, other, name) in raw for other in splits if other != part):
            raise ValueError(f"Sweep {name} occurs in more than one split for axis {j}")
        t, q, v, r = np.array(samples).T
        if (
            not np.isfinite(samples).all()
            or len(q) < 4
            or np.any(np.diff(t) <= 0)
            or q.min() < -32
            or q.max() > 113
        ):
            raise ValueError(f"Invalid or unordered samples for axis {j}, {name}")
        result[j][part].append((np.deg2rad(q), np.deg2rad(v), r))
    return dict(result)


def history(q):
    """Determine when all possible unknown slider initializations coincide."""
    # Start a fresh pair of extremes for each uninterrupted measurement.
    # Pauses and reversals inside a measurement never restart a slider.
    slips = np.empty((len(q), len(WIDTHS)))
    keep = np.zeros(len(q), dtype=bool)
    low, high = -WIDTHS, WIDTHS.copy()
    for i, delta in enumerate(np.diff(q, prepend=q[0])):
        low = np.clip(low + delta, -WIDTHS, WIDTHS)
        high = np.clip(high + delta, -WIDTHS, WIDTHS)
        slips[i] = low / WIDTHS
        keep[i] = np.max(high - low) < 1e-12
    return slips, keep


def records(blocks):
    if not blocks:
        raise ValueError("Expected at least one sweep per split")
    rows, ignored = [], 0
    for q, v, tau in blocks:
        z, keep = history(q)
        if not keep.any():
            raise ValueError("Give each sweep enough travel to resolve initial slip")
        rows.append(np.column_stack((q, v, tau, z))[keep])
        ignored += int((~keep).sum())
    return np.vstack(rows), ignored


def basis(q, lo, hi, n):
    # Each column represents the integrated contribution of a nonnegative
    # segment stiffness. Remove the constant offset before solving NNLS.
    return -np.clip((q[:, None] - lo) * n / (hi - lo) - np.arange(n), 0.0, 1.0)


def estimate(fit, kind):
    if kind not in KINDS:
        raise ValueError("Unknown model")
    q, v, tau = fit[:, :3].T
    n = 1 if kind == "linear" else NSEG
    lo, hi = float(q.min()), float(q.max())
    if hi <= lo or len(q) < 3 * (NSEG + len(WIDTHS) + 1) or not (v.min() < 0 < v.max()):
        raise ValueError("Need measurements on both legs of repeated sweeps")
    design = np.column_stack((basis(q, lo, hi, n), -v))
    if kind == "memory":
        design = np.column_stack((design, -fit[:, 3:]))
    center = design.mean(0)
    A = design - center
    if np.linalg.matrix_rank(A) < A.shape[1]:
        raise ValueError("Unidentifiable sweep. Include reversals and different speeds")
    coef, _ = nnls(A, tau - tau.mean())
    offset = tau.mean() - center @ coef
    plateau = coef[n + 1 :] if kind == "memory" else np.zeros(len(WIDTHS))
    return {
        "Nm": offset + basis(GRID, lo, hi, n) @ coef[:n],
        "range_rad": np.array([lo, hi]),
        "Ns": coef[n],
        "plateau": plateau,
    }


def predict(profile, data):
    q, v = data[:, :2].T
    return (
        np.interp(q, GRID, profile["Nm"])
        - profile["Ns"] * v
        - data[:, 3:] @ profile["plateau"]
    )


def pack(models):
    joints = sorted(models)
    t = np.stack([models[j]["Nm"] for j in joints])
    dq = GRID[1] - GRID[0]
    u = np.c_[np.zeros(len(t)), -np.cumsum(0.5 * (t[:, 1:] + t[:, :-1]) * dq, axis=1)]
    return {
        "joints": np.asarray(joints),
        "q0": GRID[0],
        "dq": dq,
        "Nm": t,
        "J": u - u.min(1, keepdims=True),
        "Ns": np.array([models[j]["Ns"] for j in joints]),
        "drag": np.zeros_like(t),
        "width": np.tile(WIDTHS[:, None], (1, len(t))),
        "plateau": np.stack([models[j]["plateau"] for j in joints], axis=1),
        "initial": np.zeros(len(t)),
        "range_rad": np.stack([models[j]["range_rad"] for j in joints]),
    }


TOLERANCE_MNM = 0.10


def choose(fitted, comparison):
    """Compare on a dedicated reversal, independently for a single axis."""
    costs = {
        name: float(
            1000.0
            * np.sqrt(
                np.mean((predict(fitted[name], comparison) - comparison[:, 2]) ** 2)
            )
        )
        for name in KINDS
    }
    if not np.isfinite(list(costs.values())).all():
        raise ValueError("Invalid validation signal")
    pick = next(
        name for name in KINDS if costs[name] <= min(costs.values()) + TOLERANCE_MNM
    )
    return pick, costs


def identify(data, *, select=False):
    rows, models = [], {key: {} for key in KINDS}
    selected = {}
    for j in sorted(data):
        scans = data[j]
        fit, n0 = records(scans["fit"])
        options = {name: estimate(fit, name) for name in KINDS}
        if select:
            comparison, nsel = records(scans.get("select", []))
            picked, costs = choose(options, comparison)
            selected[j] = options[picked]
        # Test sweeps do not participate in fitting or model selection.
        test, n1 = records(scans["test"])
        for name, model in options.items():
            models[name][j] = model
            lo, hi = model["range_rad"]
            err = predict(model, test) - test[:, 2]
            meta = {}
            if select:
                meta = {
                    "select_samples": len(comparison),
                    "excluded_select": nsel,
                    "select_rms_mNm": costs[name],
                    "select_outside_range": int(
                        ((comparison[:, 0] < lo) | (comparison[:, 0] > hi)).sum()
                    ),
                    "chosen": picked == name,
                }
            rows.append(
                {
                    "axis": j,
                    "model": name,
                    **meta,
                    "fit_samples": len(fit),
                    "test_samples": len(test),
                    "excluded_fit": n0,
                    "excluded_test": n1,
                    "outside_range": int(((test[:, 0] < lo) | (test[:, 0] > hi)).sum()),
                    "rms_mNm": float(1e3 * np.sqrt(np.mean(err**2))),
                    "p95_abs_mNm": float(1e3 * np.percentile(abs(err), 95)),
                    "max_abs_mNm": float(1e3 * abs(err).max()),
                    "damping_Nms": float(model["Ns"]),
                    "half_band_mNm": float(model["plateau"].sum() * 1000),
                }
            )
    if select:
        models["chosen"] = selected
    return {k: pack(group) for k, group in models.items()}, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--select",
        action="store_true",
        help="Use separate select sweeps to choose a model for each joint",
    )
    opts = parser.parse_args()
    laws, results = identify(read(opts.csv, select=opts.select), select=opts.select)
    opts.out.mkdir(parents=True, exist_ok=True)
    for key, law in laws.items():
        np.savez_compressed(opts.out / f"{key}.npz", **law)
    (opts.out / "residuals.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )
    for x in results:
        print(
            x["axis"],
            x["model"] + (" *" if x.get("chosen") else ""),
            round(x["rms_mNm"], 3),
            "mNm RMS",
            x["outside_range"],
            "test samples beyond training range",
        )


if __name__ == "__main__":
    main()
