"""Estimate friction from a slow unidirectional test. Offline only, no robot commands.

Supported methods:
  incline  Gravity threshold on a slowly tilted board. Static only.
  sled     Horizontal, weighed slider and tared tangential load cell.
  pinch    Opposed fingers, instrumented outer contacts and two free cards.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from card_data import G, Invalid, needed, one, read, require, save, write
from scipy.ndimage import median_filter
from scipy.signal import savgol_filter

CONTACT = ("a_normal_n", "a_tangent_n", "b_normal_n", "b_tangent_n")


def clock(rows, offset, kind, max_step):
    t = rows["time_s"] - offset * 0.001
    if "valid" in rows:
        require(
            np.all(rows["valid"] == 1.0), f"{kind}: invalid, clipped or occluded data"
        )
    if "saturated" in rows:
        require(not rows["saturated"].any(), f"{kind}: sensor saturation")
    dt = np.diff(t)
    require(
        np.max(dt) <= max_step and np.max(dt) <= 1.95 * np.median(dt),
        f"{kind}: gap in capture",
    )
    return t


def streak(mask, count):
    start, stop = np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2).T
    return [(int(i), int(j)) for i, j in zip(start, stop) if j - i >= count]


def medmad(x):
    return float(np.median(abs(x - np.median(x))) * 1.4826)


def motion(rows, cfg):
    t = clock(rows, cfg.get("camera_lag_ms", 0.0), "vision", 0.050)
    dt = np.median(np.diff(t))
    baseline = t <= t[0] + 0.25
    require(
        baseline.sum() >= 6 and t[-1] - t[0] > 0.55,
        "Need a 250 ms preloaded still interval followed by one stroke",
    )
    x = needed(rows, ("a_mm", "b_mm"))
    x -= np.median(x[baseline], axis=0)
    diff = x[:, 0] - x[:, 1]
    sigma = medmad(diff[baseline])
    require(
        sigma <= 0.055 and np.ptp(diff[baseline]) < 0.32,
        "Excessive motion or noise in baseline",
    )
    for k in ("a", "b", "pad_a", "pad_b"):
        for tail, lim in (
            ("_cross_mm", 0.46),
            ("_deg", 2.0 if k in cfg.get("marker_offsets_mm", {}) else 0.75),
        ):
            if k + tail in rows:
                require(
                    np.ptp(rows[k + tail]) < lim,
                    f"{k}: twist, lateral slip or camera motion",
                )
    require(np.ptp(x[:, 1]) < 0.48, "Bottom card is moving relative to the fixture")
    # The tags are outside the load path. Relative motion can be skin shear,
    # detachment from a backer, or pad slip. None is treated as inter-card slip.
    pad = None
    if cfg["method"] == "pinch":
        z = needed(rows, ("pad_a_mm", "pad_b_mm"))
        z -= np.median(z[baseline], axis=0)
        pad = np.max(abs(z - x), axis=0)
        require(
            max(pad) < cfg.get("pad_tolerance_mm", 0.35),
            "Pad/backing relative motion or excessive compliance. Cannot identify a single sliding interface",
        )
    threshold = max(0.145, 6.0 * sigma)
    require(diff.min() > -threshold * 1.5, "Motion opposite to calibrated axis")
    require(
        (np.maximum.accumulate(diff) - diff).max() < 0.43,
        "Reverse motion or lost track. Use one stroke",
    )
    spans = streak(diff > threshold, 3)
    i = None
    if spans:
        i = spans[0][0]
        require(t[i] - t[0] > 0.28, "Preload was moving")
        require(diff.max() > max(0.55, 2.0 * threshold), "Ambiguous short motion")
    else:
        require(diff.max() < threshold, "Transient false start")
    details = {
        "vision_hz": float(1.0 / dt),
        "stroke_mm": float(diff[-1]),
        "noise_mm": sigma,
        "trigger_mm": float(threshold),
        "trigger_s": None if i is None else float(t[i]),
        "outer_residual_mm": None if pad is None else pad.tolist(),
    }
    return t, diff, i, details


def incline(t, x, i, rows, cfg):
    angle = needed(rows, ["angle_deg"])[:, 0]
    init = np.median(angle[t - t[0] <= 0.25])
    theta = angle - init + cfg.get("initial_angle_deg", 0.0)
    last = len(t) - 1 if i is None else i
    require(
        np.min(theta[:last]) > -0.4 and 0.3 < theta[last] < 45.0,
        "Unexpected tilt. Place the initially level board moving downhill to the right",
    )
    require(
        max(np.maximum.accumulate(theta[:last]) - theta[:last]) < 0.36,
        "Board tilted backwards before slip",
    )
    j = int(np.searchsorted(t, t[last] - 0.38))
    rate = abs((theta[last] - theta[j]) / (t[last] - t[j]))
    require(rate < 2.1, "Tilt too fast near onset")
    if i is None:
        result = {
            "status": "lower_bound",
            "mu_static_lower": float(np.tan(np.deg2rad(theta[-1]))),
        }
    else:
        # Locate last frame at rest. Display an observation bracket, not a
        # statistical confidence interval and not a dynamic coefficient.
        candidates = np.flatnonzero(x[:i] < max(0.07, 0.4 * x[i]))
        require(len(candidates), "No rest frame before slide")
        j = int(candidates[-1])
        lo, hi = np.percentile(theta[max(0, j - 2) : i + 1], [0, 100])
        a = 0.5 * (lo + hi)
        result = {
            "status": "static_only",
            "onset_angle_deg": float(a),
            "last_rest_s": float(t[j]),
            "mu_static": float(np.tan(np.deg2rad(a))),
            "mu_static_observation_bracket": np.tan(np.deg2rad([lo, hi])).tolist(),
            "tilt_deg_s": float(rate),
        }
    return result, {"time_s": t, "slip_mm": x, "tilt_deg": theta}


def contact_forces(folder, cfg, kind):
    raw = read(folder / (kind + ".csv"))
    ts = clock(raw, one(cfg, kind + "_lag_ms"), kind, 0.041)
    if kind == "pull":
        slope = np.deg2rad(one(cfg, "pull_up_deg"))
        pull = needed(raw, ["pull_n"])[:, 0] - one(cfg, "tare_n")
        mass = one(cfg, "sled_g", positive=True) * 0.001
        # The total moving mass includes the card, tag, holder and weights.
        return ts, np.c_[mass * G - pull * np.sin(slope), pull * np.cos(slope)], {}
    f = needed(raw, CONTACT)
    ma, mb = [one(cfg, "mass_" + k + "_g", positive=True) * 0.001 for k in ("a", "b")]
    gt, gn = one(cfg, "gravity_t_m_s2"), one(cfg, "gravity_n_m_s2")
    require(
        abs(np.hypot(gt, gn) - G) < 0.1,
        "The gravity vector must lie in the calibrated tangent-normal plane",
    )
    # +n from B to A. Compression is positive at either finger. Both
    # tangential channels describe actions ON the sheets along the same +t.
    na, ta, nb, tb = f.T
    first = np.c_[na - ma * gn, ta + ma * gt]
    second = np.c_[nb + mb * gn, -tb - mb * gt]
    mid = (first + second) * 0.5
    imbalance = np.abs(first - second)
    lim = np.maximum(0.085, 0.135 * abs(mid[:, 0]))
    require(
        np.all(imbalance.max(1) < lim),
        "Opposing contact forces do not balance. Check offsets, axes, supports or acceleration",
    )
    return ts, mid, {"max_difference_n": imbalance.max(0).tolist()}


def load(folder, cfg, t):
    kinds = ["pull"] if cfg["method"] == "sled" else cfg.get("sources", [])
    require(
        isinstance(kinds, list)
        and kinds
        and (
            kinds == ["pull"]
            if cfg["method"] == "sled"
            else set(kinds) <= {"joint", "tactile"} and len(set(kinds)) == len(kinds)
        ),
        "Choose measured force channels explicitly",
    )
    signals = {}
    details = {}
    for k in kinds:
        ts, ft, stats = contact_forces(folder, cfg, k)
        require(
            ts[0] <= t[0] + 1e-7 and ts[-1] >= t[-1] - 1e-7,
            f"{k}: force data do not bracket video after lag correction",
        )
        require(ft[:, 0].min() > 0.08, "Load too low or contact lost")
        signals[k] = ts, ft
        details[k] = stats | {"rate_hz": float(1.0 / np.median(np.diff(ts)))}
    use = max(kinds, key=lambda k: details[k]["rate_hz"])
    tt, force = signals[use]
    rows = (tt >= t[0]) & (tt <= t[-1])
    tt = tt[rows]
    force = force[rows]
    require(len(tt) > 18, "Insufficient force history")
    if len(kinds) > 1:
        other = next(k for k in kinds if k != use)
        st, sf = signals[other]
        ok = (st >= t[0]) & (st <= t[-1])
        diff = np.abs(
            np.stack([np.interp(st[ok], tt, v) for v in force.T], axis=1) - sf[ok]
        )
        details["channel_difference_p95_n"] = np.quantile(diff, 0.95, axis=0).tolist()
        limit = max(0.075, float(0.10 * np.median(force[:, 0])))
        require(
            np.max(diff) < 1.8 * limit
            and np.max(details["channel_difference_p95_n"]) < limit,
            "Joint and fingertip estimates disagree after alignment",
        )
        # Keep the high-rate signal for the peak. The second channel checks
        # consistency, avoiding a false assumption of independent errors.
    return tt, force, use, details


def forced(t, x, i, cfg, folder):
    target = one(cfg, "speed_mm_s", positive=True)
    tt, ft, primary, checks = load(folder, cfg, t)
    dt = np.median(np.diff(tt))
    width = max(3, 2 * int(0.004 / dt) + 1) if dt < 0.008 else 1
    n, shear = median_filter(ft, size=(width, 1), mode="nearest").T
    require(np.ptp(n) / np.median(n) < 0.18, "Normal force changed too much")
    mu = shear / n
    ratio0 = mu[tt < tt[0] + 0.2]
    require(
        abs(np.median(ratio0)) < 0.065 and medmad(ratio0) < 0.035,
        "Large initial shear or noisy force zero",
    )
    result = {
        "primary": primary,
        "channels": checks,
        "normal_n": float(np.median(n)),
        "force_median_window_samples": width,
    }
    trace = {
        "time_s": tt,
        "slip_mm": np.interp(tt, t, x),
        "normal_n": n,
        "shear_n": shear,
        "ratio": mu,
    }
    if i is None:
        bound = float(np.quantile(mu, 0.985))
        require(bound > 0.025, "No appreciable shear applied")
        return result | {"status": "lower_bound", "mu_static_lower": bound}, trace
    # Start the force window before the displacement passes the detection
    # threshold. The slip threshold is never treated as the peak force time.
    reach = float(t[i])
    # The optical displacement threshold can lag breakaway when the
    # tangential speed ramps slowly. Include the complete final loading ramp.
    pre = (tt >= max(reach - 0.49, t[0] + 0.23)) & (tt <= reach + 1e-7)
    require(pre.sum() >= 4, "Insufficient force samples near breakaway")
    idx = int(np.flatnonzero(pre)[np.argmax(mu[pre])])
    require(
        tt[idx] - tt[pre][0] > dt and mu[idx] > 0.025,
        "No resolved loading peak near incipient slip",
    )
    result.update(
        status="static_only",
        mu_static=float(mu[idx]),
        peak_s=float(tt[idx]),
        peak_tangent_n=float(shear[idx]),
        peak_normal_n=float(n[idx]),
        peak_window_s=[float(tt[pre][0]), float(tt[pre][-1])],
        resolution_warning=bool(dt > 0.01),
    )
    # Differentiate the optical trajectory on a uniform grid after filtering.
    grid = np.linspace(t[0], t[-1], len(t))
    d = grid[1] - grid[0]
    win = max(7, int(0.07 / d) * 2 + 1)
    vv = savgol_filter(np.interp(grid, t, x), win, 2, deriv=1, delta=d)
    vel = np.interp(tt, grid, vv)
    good = (
        (tt > reach + 0.15)
        & (tt < t[-1] - 0.09)
        & (np.abs(vel - target) < 0.18 * target)
    )
    runs = streak(good, max(5, round(0.15 / dt)))
    stable = np.zeros(len(tt), bool)
    for left, right in runs:
        if trace["slip_mm"][right - 1] - trace["slip_mm"][left] >= 0.85:
            stable[left:right] = True
    trace.update(speed_mm_s=vel, steady=stable.astype(int))
    if stable.any():
        values = mu[stable]
        require(
            values.min() > 0 and np.median(values) < mu[idx] + 0.05,
            "Sliding sign or peak inconsistent. Check synchronization and acceleration",
        )
        require(medmad(values) < 0.055, "Unstable sliding resistance")
        result.update(
            status="ok",
            mu_kinetic=float(np.median(values)),
            kinetic_mad=medmad(values),
            speed_mm_s=float(np.median(vel[stable])),
            steady_ms=float(
                sum(tt[r - 1] - tt[l] for l, r in streak(stable, 1)) * 1000.0
            ),
            steady_s=[[float(tt[i]), float(tt[j - 1])] for i, j in streak(stable, 1)],
        )
        result["separate_peak_resolved"] = bool(
            mu[idx] - np.median(values) > max(0.012, 4 * medmad(values)) and dt <= 0.01
        )
    return result, trace


def analyze(folder):
    folder = Path(folder)
    cfg = json.loads((folder / "config.json").read_text())
    source = cfg.get("origin")
    require(
        source in ("synthetic", "simulation", "measured"),
        "Declare origin (synthetic, simulation, measured)",
    )
    require(cfg.get("method") in ("incline", "sled", "pinch"), "Unknown test method")
    require(
        cfg.get("interface") in ("card_card", "pad_card", "case_card", "nail_card"),
        "Choose interface",
    )
    require(
        cfg["method"] != "pinch" or cfg["interface"] == "card_card",
        "Pinch identifies the inter-card interface only",
    )
    rows = read(folder / "vision.csv")
    t, x, i, details = motion(rows, cfg)
    if cfg["method"] == "incline":
        results, trace = incline(t, x, i, rows, cfg)
    else:
        results, trace = forced(t, x, i, cfg, folder)
    report = {"config": cfg, "vision": details, **results}
    return report, trace


def reject(folder, err):
    save(folder / "estimate.json", {"status": "rejected", "reason": str(err)})
    (folder / "diagnostic.csv").unlink(missing_ok=True)


def run(folder):
    folder = Path(folder)
    try:
        report, trace = analyze(folder)
    except (ValueError, TypeError, KeyError, FileNotFoundError) as err:
        reject(folder, err)
        raise
    write(folder / "diagnostic.csv", trace)
    save(folder / "estimate.json", report)
    print(
        folder,
        report["status"],
        {
            k: round(v, 5)
            for k, v in report.items()
            if k in ("mu_static", "mu_kinetic", "mu_static_lower")
        },
    )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="+", type=Path)
    opts = p.parse_args()
    for folder in opts.folder:
        try:
            run(folder)
        except Invalid as e:
            p.error(str(e))
