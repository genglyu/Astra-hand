"""Independent pairing and verification of shadow decisions. No model fitting or simulation."""

import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from thumb_attention_stats import read
from thumb_margin import TARGETS, decide, estimate, features
from thumb_margin_fit import dataset
from thumb_timing_data import write_csv

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/pen/thumb_margin"


def summary(folder):
    output = []
    details = []
    live = read(folder / "online.csv")
    online = {(int(r["seed"]), int(r["sub"]), r["variant"]): r for r in live}
    assert len(live) == len(online) == 640
    interior = read(folder / "interior.csv")
    mids = {
        (int(r["seed"]), int(r["sub"]), int(r["urad"])): int(r["passed"])
        for r in interior
    }
    assert len(mids) == len(interior) == 960
    with np.load(folder / "policy.npz", allow_pickle=False) as weights:
        for sub in (1, 2, 4):
            raw, x, v, y = dataset(folder, f"test_{sub}")
            assert np.array_equal(raw["seed"], np.arange(5820000, 5820160))
            mid = np.array(
                [mids[s, sub, -100] and mids[s, sub, 100] for s in raw["seed"]]
            )
            for variant, view in [("local", None), ("rgb", v)]:
                key = f"s{min(sub, 2)}_{variant}"
                inputs = features(x, view)
                pred = estimate(weights, key, inputs)
                decision = np.asarray([decide(weights, key, a, sub) for a in inputs])
                if sub == 4:
                    assert (decision == "unknown").all()
                for i, r in enumerate(raw):
                    if sub != 4:
                        obs = online[r["seed"], sub, variant]
                        assert (
                            decision[i] == obs["decision"]
                            and int(obs["passed"]) == y[i, 0]
                        )
                        np.testing.assert_allclose(
                            pred[i],
                            [float(obs[t]) for t in TARGETS],
                            rtol=0,
                            atol=1e-12,
                        )
                    details.append(
                        dict(
                            seed=r["seed"],
                            sub=sub,
                            group=r["group"],
                            variant=variant,
                            decision=decision[i],
                            mid=int(mid[i]),
                            **dict(zip(TARGETS, y[i], strict=True)),
                            **{
                                "p_" + k: round(p, 7)
                                for k, p in zip(TARGETS, pred[i], strict=True)
                            },
                        )
                    )
                for group in ("all", "draft", "mix"):
                    mask = (
                        raw["group"] == group
                        if group != "all"
                        else np.ones(len(raw), bool)
                    )
                    passed = mask & (decision == "candidate")
                    true = y[:, 1].astype(bool)
                    auc = (
                        roc_auc_score(true[mask], pred[mask, 1])
                        if len(set(true[mask])) == 2
                        else None
                    )
                    output.append(
                        {
                            "sub": sub,
                            "variant": variant,
                            "group": group,
                            "total": mask.sum(),
                            "nominal": y[mask, 0].sum(),
                            "both200": true[mask].sum(),
                            "interior_lost": (mask & true & ~mid.astype(bool)).sum(),
                            "minus600": y[mask, 2].sum(),
                            "plus600": y[mask, 3].sum(),
                            "both600": y[mask, 4].sum(),
                            "candidates": passed.sum(),
                            "correct": (passed & true).sum(),
                            "wrong": (passed & ~true).sum(),
                            "wrong_dense": (passed & ~(true & mid.astype(bool))).sum(),
                            "unknown": (mask & (decision == "unknown")).sum(),
                            "auc": round(auc, 4) if auc is not None else None,
                            "brier": round(
                                np.mean((pred[mask, 1] - true[mask]) ** 2), 5
                            ),
                        }
                    )
    return output, details


def waiting(folder):
    rows = []
    for sub in (1, 2):
        r = np.genfromtxt(
            folder / f"wait_{sub}.csv",
            names=True,
            dtype=None,
            encoding="utf8",
            delimiter=",",
        ).reshape(-1, 6)
        s, _, _, y = dataset(folder, f"test_{sub}")
        assert (r["delay_ms"] == [0, 1, 5, 10, 20, 40]).all()
        assert (r["seed"] == s["seed"][:, None]).all()
        np.testing.assert_array_equal(r[:, 0]["passed"], y[:, 0])
        for j in range(6):
            z = r[:, j]
            rows.append(
                {
                    "sub": sub,
                    "delay_ms": z["delay_ms"][0],
                    "total": len(z),
                    "measured": z["measured"].sum(),
                    "sustained": z["sustained"].sum(),
                    "passed": z["passed"].sum(),
                    "lost": (z["passed"] < y[:, 0]).sum(),
                    "gained": (z["passed"] > y[:, 0]).sum(),
                    "abs_dy_mm": round(abs(z["dy_mm"]).mean(), 6),
                }
            )
    return rows


if __name__ == "__main__":
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else REPORT
    stats, details = summary(folder)
    for name, rows in [
        ("summary", stats),
        ("forecasts", details),
        ("delays", waiting(folder)),
    ]:
        if len(sys.argv) > 1:
            write_csv(folder / f"{name}.csv", rows)
        else:
            assert read(folder / f"{name}.csv") == [
                {k: "" if v is None else str(v) for k, v in r.items()} for r in rows
            ]
