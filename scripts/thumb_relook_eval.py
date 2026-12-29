"""Evaluate frozen choices on held-out physical branches. No trajectory or score enters the policy."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
from thumb_pause import DECIDE, PHOTO, RETURN
from thumb_pause_data import SHIFTS, write_csv
from thumb_relook_actions import BANK, KEYS
from thumb_relook_data import EARLY, LATE
from thumb_relook_fit import archive, feature, infer, risk
from thumb_relook_grasp import H

POLICIES = (
    "previous",
    "adjust",
    "grip",
    "local",
    "early",
    "late",
    "skip_grip",
    "full",
    "delayed",
)


def cache(model, d):
    def branch(key, x, v, first, choice):
        m = model[key]
        scores = np.zeros((len(x), 3, len(BANK)))
        scores[:] = -np.inf
        for j in range(3):
            # Missing observations cannot invalidate the local score or
            # suppress a different exposure.
            ids = (
                np.ones(len(x), dtype=bool)
                if not j
                else np.isfinite(v[:, j - 1]).all(1)
            )
            if not ids.any():
                continue
            a = feature(x[ids], first[ids], choice[ids], v[ids, j - 1] if j else None)
            p = infer(m["heads"][j], a)
            scores[ids, j, : p.shape[1]] = p
        # Only the local head can choose a capture time.
        stamps = np.where(scores[:, 0].max(1) < m["threshold"], m["time"], 0)
        return np.column_stack([scores.argmax(2), scores[:, 0, :8].argmax(1)]), stamps

    ix = d["ix"]
    return (
        risk(model, d),
        branch("normal", d["x"], d["view"], d["first"], d["choices"]),
        branch("return", d["after"], d["after_view"], d["first"][ix], d["choices"][ix]),
        {i: j for j, i in enumerate(ix)},
    )


def row(model, d, preds, i, mode):
    risk_score, normal, recovered, ids = preds
    case = d["cases"][i]
    seed, group, noise, sub, delay, eta = case
    hold, contact, free = map(int, d["flags"][i])
    reply = (PHOTO if hold else DECIDE) + delay
    hazard = risk_score[i] > model["cutoff"] and d["allowed"][i] and d["available"][i]
    again = bool(hazard and mode not in ("previous", "adjust", "skip_grip"))
    start = reply + H * again
    launch = start + RETURN if hold else max(110, reply)
    sensed = 1
    if again:
        ix = ids[i]
        actions, times = recovered
        outcome = d["regrasp"][ix]
        sensed = int(outcome[0, 17])
        free = d["after_free"][ix]
    else:
        ix = i
        actions, times = normal
        outcome = d["y"][i]
    action = stamp = used = 0
    if hold and contact and sensed and free and mode not in ("previous", "grip"):
        stamp = int(
            {"early": EARLY, "late": LATE, "adjust": 0, "local": 0}.get(mode, times[ix])
        )
        views = d["after_view" if again else "view"]
        used = int(
            stamp > 0
            and mode != "delayed"
            and np.isfinite(views[ix, (EARLY, LATE).index(stamp)]).all()
        )
        j = (0, EARLY, LATE).index(stamp) if used else (3 if stamp == LATE else 0)
        action = int(actions[ix, j])
    actual = outcome[action]
    result = {key: actual[j] for j, key in enumerate(KEYS)}
    if not contact:
        status = "grip"
    elif not sensed:
        status = "second_grip"
    elif not result["ready"]:
        status = "support"
    else:
        status = "launched"
    assert status == "launched" or not result["ok"]
    return dict(
        seed=seed,
        sub=sub,
        group=group,
        noise=noise,
        delay=delay,
        eta=eta,
        policy=mode,
        hold=hold,
        reply=reply,
        advice=SHIFTS[d["choices"][i]],
        risk=round(risk_score[i], 6) if hold and contact else "",
        regrip=int(again),
        grip_verified=int(actual[16]) if again else "",
        stamp=stamp,
        capture=start + stamp if stamp else "",
        used=used,
        action=action,
        kind=BANK[action][0],
        launch=launch,
        status=status,
        baseline_bad=int(hold and contact and not d["y"][i, 0, 1]),
        **{k: int(v) if k in KEYS[:9] else round(v, 6) for k, v in result.items()},
    )


def summarize(rows, base, local):
    launched = [a for a in rows if a["status"] == "launched"]
    hold = [a for a in rows if a["hold"]]
    re = [a for a in rows if a["regrip"]]
    bad = [a for a in rows if a["baseline_bad"]]
    out = {
        "sub": rows[0]["sub"],
        "policy": rows[0]["policy"],
        "n": len(rows),
        "held": len(hold),
        "succeeded": sum(a["ok"] for a in rows),
        "held_ok": sum(a["ok"] for a in hold),
        "bad": len(bad),
        "bad_recovered": sum(a["ok"] for a in bad),
        "regrip": len(re),
        "true_grip": sum(a["grip_verified"] for a in re),
        "regrip_restored": sum(a["restored"] for a in re),
        "regrip_ok": sum(a["ok"] for a in re),
        "extra": sum(a["stamp"] > 0 for a in rows),
        "used": sum(a["used"] for a in rows),
        "early": sum(a["stamp"] == EARLY for a in rows),
        "late": sum(a["stamp"] == LATE for a in rows),
        "pulse": sum(a["kind"] == "thumb" for a in rows),
        "flick": sum(a["kind"] == "flick" for a in rows),
        "launched": len(launched),
        "veto": len(rows) - len(launched),
        "invalid": sum(1 - a["restored"] for a in launched),
        "held_invalid": sum(1 - a["restored"] for a in launched if a["hold"]),
        "limits_failed": sum(1 - a["safe"] for a in launched),
        "avg_launch": round(np.mean([a["launch"] for a in rows]), 2),
    }
    out["bad_restored"] = sum(a["restored"] for a in bad)
    for label, ref in [("previous", base), ("local", local)]:
        delta = np.array([a["ok"] - b["ok"] for a, b in zip(rows, ref, strict=True)])
        n = int(sum(delta != 0))
        good = int(sum(delta > 0))
        out[label + "_rescued"] = good
        out[label + "_lost"] = n - good
        out[label + "_p"] = round(binomtest(good, n).pvalue, 10) if n else 1.0
    return out


def evaluate(folder, split="test"):
    model = json.loads((folder / "policy.json").read_text())
    d = archive(folder, split)
    pred = cache(model, d)
    tables = {}
    for k in POLICIES:
        tables[k] = [row(model, d, pred, i, k) for i in range(len(d["cases"]))]
    summ = []
    for sub in sorted({c[3] for c in d["cases"]}):
        part = {k: [r for r in v if r["sub"] == sub] for k, v in tables.items()}
        for rows in part.values():
            s = summarize(rows, part["previous"], part["local"])
            print(
                *[
                    s[v]
                    for v in (
                        "sub",
                        "policy",
                        "succeeded",
                        "extra",
                        "regrip",
                        "bad",
                        "bad_recovered",
                        "invalid",
                        "limits_failed",
                        "previous_rescued",
                        "previous_lost",
                        "local_rescued",
                        "local_lost",
                    )
                ]
            )
            summ.append(s)
        if split == "old":
            assert sum(a["ok"] for a in part["previous"]) == [40, 66][sub - 1]
        for a, b in zip(part["delayed"], part["local"], strict=True):
            assert a["launch"] == b["launch"] and not a["used"]
            if a["stamp"] == LATE and b["kind"] == "thumb":
                assert a["kind"] != "thumb"
            else:
                assert (a["action"], a["ok"]) == (b["action"], b["ok"])
    write_csv(folder / f"{split}_summary.csv", summ)
    write_csv(folder / f"{split}_decisions.csv", tables["full"])
    write_csv(
        folder / f"{split}_paired.csv",
        [
            dict(
                seed=r["seed"],
                sub=r["sub"],
                **{k: t[i]["ok"] for k, t in tables.items()},
            )
            for i, r in enumerate(tables["full"])
        ],
    )
    return tables


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("splits", nargs="*", default=("old", "test"))
    a = p.parse_args()
    for s in a.splits:
        evaluate(a.folder, s)
