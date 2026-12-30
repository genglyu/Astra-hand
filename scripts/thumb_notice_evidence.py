"""Use the unused 634 reversals to test promises about support, not later spins."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
from thumb_defer_evidence import plain, table
from thumb_defer_fit import sha
from thumb_defer_sim import bundle, data, save
from thumb_defer_source import DEST as PARENT
from thumb_interrupt import DUE, LAGS, Return
from thumb_interrupt_evidence import last, once_lost
from thumb_notice import FILE, NAMES, frozen, online, predict
from thumb_relook_data import pool
from thumb_room_census import SUBSTEPS
from thumb_signal_trials import DEST, pairs

FILES = ("notice_summary.json", "notice.csv", "notice_by_k.csv")
PROBES = "notice.npz"


def branch(item):
    c, first = item
    s = Return(c, first)
    s.release(0)
    r = s.r
    # Observations of the original motion only. Stop here for the predictor.
    pad = s.f.sensor.pad[r - 24 : r + max(LAGS) + 1, 1:].min(1)
    now = pad[24:].copy()
    floor = np.minimum.accumulate(pad)[24:]
    original = s.f.s[r * s.sub : (r + max(LAGS)) * s.sub].copy()
    # A separate branch at every k, for independent physical scoring only.
    stats = []
    for k in LAGS:
        s.lag = k
        s.release(DUE)
        if k == 0:
            reference = s.hold.copy()
        np.testing.assert_array_equal(
            s.f.s[r * s.sub : (r + k) * s.sub], original[: k * s.sub]
        )
        z = s.f.sensor.pad[r - 24 : r + DUE + 1, 1:].min(1)
        np.testing.assert_array_equal(pad[: 24 + k + 1], z[: 24 + k + 1])
        loss = np.flatnonzero(z <= 0.02) - 24
        bad = int(loss[0]) if len(loss) else -1
        stop = max(bad, k) if bad >= 0 else DUE
        real = s.supported(r - 25, r + stop)
        stats.append([bad, stop, *real])
    return {
        "seed": c[0],
        "sub": s.sub,
        "history": int(s.history),
        "at_r": s.observations[1],
        "now": now,
        "floor": floor,
        "reference": reference,
        "observed": stats,
    }


def validate(z, work, d, ix):
    np.testing.assert_array_equal(
        np.c_[z["seed"], z["sub"]], [(c[0], c[3]) for c, _ in work]
    )
    for name in ("seed", "sub", "history"):
        np.testing.assert_array_equal(z[name], d[name][ix])
    np.testing.assert_array_equal(z["at_r"], d["preview"][ix, 1])
    np.testing.assert_array_equal(z["reference"], d["hold"][ix, -1])
    bad, stop, force, span, contact = np.moveaxis(z["observed"], -1, 0)
    np.testing.assert_array_equal(stop, np.where(bad < 0, DUE, np.maximum(bad, LAGS)))
    np.testing.assert_array_equal(
        (bad >= 0) & (bad <= np.asarray(LAGS)), z["floor"] <= 0.020
    )
    np.testing.assert_array_equal((force > 0.005) & (span < 1), contact == 1)
    assert z["floor"].shape == (len(work), len(LAGS))
    assert (
        np.isfinite(z["observed"]).all()
        and np.isin(bad, [-1, *range(1, DUE + 1)]).all()
    )
    np.testing.assert_array_equal(contact[:, 0], z["reference"][:, 3])


def collect(folder, parent, jobs):
    frozen(parent)
    work = pairs(folder)
    d = data(folder / "cues.npz")
    root = folder / "parts"
    root.mkdir(exist_ok=True, parents=True)
    chunks = []
    with pool(jobs) as workers:
        for i in range(0, len(work), 24):
            group = work[i : i + 24]
            path = root / f"notice_{i:05}.npz"
            if not path.exists():
                block = bundle(list(workers.map(branch, group)))
                validate(block, group, d, slice(i, i + len(group)))
                save(path, **block)
            part = data(path)
            validate(part, group, d, slice(i, i + len(group)))
            chunks.append(part)
            print("notice", i + len(group), len(work), flush=True)
    z = {k: np.concatenate([a[k] for a in chunks]) for k in chunks[0]}
    save(
        folder / PROBES,
        **z,
        source=sha(folder / "cues.npz"),
        model=sha(parent / FILE),
        lags=LAGS,
        fields=["first_pad", "through", "min_n", "span_mm", "retained"],
    )


def paired(after, before, seed, scale=1):
    a, b = np.asarray(after), np.asarray(before)
    if (
        len(a) == 0
        or a.ndim != 1
        or a.shape != b.shape
        or not np.isfinite(np.c_[a, b]).all()
    ):
        raise ValueError("require one pair per start")
    diff = a.astype(float) - b.astype(float)
    value, freq = np.unique(diff, return_counts=True)
    # Exactly equivalent to paired sampling with replacement over starts.
    draws = np.random.default_rng(seed).multinomial(
        len(diff), freq / len(diff), size=20000
    )
    lo, hi = np.quantile((draws @ value) * scale / len(diff), [0.025, 0.975])
    return {
        "before": float(b.mean() * scale),
        "after": float(a.mean() * scale),
        "difference": float(diff.mean() * scale),
        "lower": float(lo),
        "upper": float(hi),
        "increased": (diff > 0).sum(),
        "decreased": (diff < 0).sum(),
        "seed": seed,
    }


def valid(z):
    evidence = z["observed"]
    return (
        (evidence[..., 0] < 0) & (evidence[..., 4] == 1) & (z["history"][:, None] == 1)
    )


def assess(sub, z, pred):
    use = z["sub"] == sub
    ix = np.flatnonzero(use)
    y = valid(z)[use]
    status = z["observed"][use]
    guard = z["floor"][use] > 0.020
    assert not (y & ~guard).any()
    answers = {k: v[use] for k, v in pred.items()}
    n = len(ix)
    info = {
        "n": n,
        "available": y.sum(),
        "available_by_k": y.sum(0),
        "opportunity_returns": once_lost(y).sum(),
        "end_sensed": (status[..., 0] < 0).sum(),
        "sensor_pass_physical_failure": (
            (status[..., 0] < 0) & (status[..., 4] == 0)
        ).sum(),
        "declined": (~guard).sum(),
        "interrupted": (guard & (status[..., 0] >= 0)).sum(),
        "methods": {},
    }
    summaries = []
    tally = {}
    decisions = {}
    for key, offer in answers.items():
        assert not once_lost(offer).any()
        if key not in ("fixed", "early"):
            assert not (offer & ~guard).any()
        good = offer & y
        error = offer & ~y
        missed = ~offer & y
        assert int(good.sum() + missed.sum()) == int(y.sum())
        assert (error.any(1) == (last(offer) > last(y))).all()
        tally[key] = good.sum(1), error.any(1)
        decisions[key] = last(offer)
        info["methods"][key] = {
            "total": offer.sum(),
            "valid": good.sum(),
            "missed": missed.sum(),
            "overclaims": error.sum(),
            "starts_with_overclaim": error.any(1).sum(),
            "veto_on_arrival": (offer & ~guard).sum(),
            "veto_later": (error & guard & (status[..., 0] >= 0)).sum(),
            "not_supported": (error & (status[..., 0] < 0)).sum(),
            "mean_valid": good.sum(1).mean(),
            "first_refusal_histogram": np.bincount(
                last(offer) + 1, minlength=len(LAGS) + 1
            ),
        }
        for k in LAGS:
            summaries.append(
                {
                    "sub": sub,
                    "method": key,
                    "k": k,
                    "n": n,
                    "possible": y[:, k].sum(),
                    "offered": offer[:, k].sum(),
                    "valid": good[:, k].sum(),
                    "overclaims": error[:, k].sum(),
                    "missed": missed[:, k].sum(),
                    "veto_on_arrival": (offer[:, k] & ~guard[:, k]).sum(),
                }
            )
    info["local_vs_fixed"] = {
        "valid_ticks": paired(tally["local"][0], tally["fixed"][0], 300900 + sub),
        "overclaim_pp": paired(tally["local"][1], tally["fixed"][1], 300910 + sub, 100),
    }
    rows = []
    horizon = last(y)
    for j, i in enumerate(ix):
        rows.append(
            {
                "seed": z["seed"][i],
                "sub": sub,
                "support_mask": "".join(map(str, y[j].astype(int))),
                "last_through": horizon[j],
                **{key: v[j] for key, v in decisions.items()},
            }
        )
    return info, summaries, rows


def audit(folder, parent, out, physics):
    m = frozen(parent)
    z = data(folder / PROBES)
    work = pairs(folder)
    d = data(folder / "cues.npz")
    assert z["model"] == sha(parent / FILE) and z["source"] == sha(folder / "cues.npz")
    np.testing.assert_array_equal(z["lags"], LAGS)
    assert np.all(z["seed"] // 10000 == 634)
    validate(z, work, d, slice(None))
    inputs = z["at_r"], z["now"], z["floor"]
    pred = predict(m, *inputs)
    assert tuple(pred) == NAMES
    # Independently check the causal evaluation with no future observations.
    online_decisions = bundle([online(m, *item) for item in zip(*inputs, strict=True)])
    for key, value in pred.items():
        np.testing.assert_array_equal(value, online_decisions[key])
    result = {
        "source": str(z["source"]),
        "model": str(z["model"]),
        "probes": sha(folder / PROBES),
        "decision_checks": len(work) * len(LAGS),
        "last_index_bins": list(range(-1, len(LAGS))),
        "sub": {},
    }
    events, counts = [], []
    for sub in SUBSTEPS:
        report, cases, details = assess(sub, z, pred)
        result["sub"][str(sub)] = report
        counts.extend(cases)
        events.extend(details)
        if physics:
            group = np.flatnonzero(z["sub"] == sub)
            for i in (group[0], group[len(group) // 2]):
                for key, value in branch(work[i]).items():
                    np.testing.assert_array_equal(z[key][i], value)
        print(sub, report["local_vs_fixed"], flush=True)
    table(out / "notice.csv", events)
    table(out / "notice_by_k.csv", counts)
    (out / "notice_summary.json").write_text(
        json.dumps(result, default=plain, allow_nan=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path, nargs="?", default=DEST)
    p.add_argument("--parent", type=Path, default=PARENT)
    p.add_argument("--jobs", type=int, default=4)
    operation = p.add_mutually_exclusive_group()
    operation.add_argument("--run", action="store_true")
    operation.add_argument("--verify", action="store_true")
    p.add_argument("--physics", action="store_true")
    a = p.parse_args()
    if a.run:
        collect(a.folder, a.parent, a.jobs)
    if a.verify:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            audit(a.folder, a.parent, out, a.physics)
            for name in FILES:
                if (out / name).read_bytes() != (a.folder / name).read_bytes():
                    raise ValueError("changed notice evidence")
    else:
        audit(a.folder, a.parent, a.folder, a.physics)
