"""Independent offline proposals for the same hand. Do not change a default.

The live record is the source of paired trials. Neither unchosen grid points nor
the extra stress tests are treated as separate test subjects.
"""

import argparse
import json
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from thumb_pause_data import write_csv
from thumb_relook_audit import rows
from thumb_relook_bridge import FRAMEWORK, HERE, contract
from thumb_relook_data import PREVIOUS, REPORT
from thumb_room_census import SUBSTEPS
from thumb_room_live import check_all
from thumb_room_policy import METHODS
from thumb_room_sim import STEPS
from weftlark.learning import History, decide, identity
from weftlark.lock import Archive, Refusal, canonical

PLAN = {
    "study": "Pointwise retention after second release +40 ms. No installation.",
    "subject": "wave.01.right",
    "scope": "630 series, decision reached before changing either finger",
    "unit": "one seed, paired at all three offsets, separate review per substep",
    "base": "old",
    "proposals": ["options", "compact", "aim"],
    "supplement": "aim was nominated on 628 calibration, separately captured",
    "offsets_mm_s": list(STEPS),
    "fail": "a previously completed trial is lost or a new invalid launch or limit violation occurs at any offset",
    "unknown": "either trial vetoed at any offset, unless a loss already applies",
    "pass": "otherwise",
}


def finding(before, after):
    unknown = False
    for d, x, y in zip(STEPS, before, after, strict=True):
        assert (
            all(x[k] == y[k] for k in ("seed", "sub", "delta")) and int(x["delta"]) == d
        )
        if (x["ok"] == "1" and y["ok"] != "1") or any(
            x[k] != "0" and y[k] == "0" for k in ("restored", "safe")
        ):
            return "fail"
        unknown |= x["status"] != "launched" or y["status"] != "launched"
    return "unknown" if unknown else "pass"


def revision(name):
    return "v2." + str(101 + METHODS.index(name))


def practice(folder, store):
    source = store.put(
        canonical(
            {
                file: store.put((folder / file).read_bytes())
                for file in (
                    "pilot.npz",
                    "search.npz",
                    "rank_pose.npz",
                    "rank_room.npz",
                    "preparations.json",
                    "practice.npz",
                    "calibration.npz",
                )
            }
        )
    )
    records = []
    for phase in ("practice", "calibration"):
        with np.load(folder / f"{phase}.npz") as data:
            for i, (seed, sub) in enumerate(
                zip(data["seed"], data["sub"], strict=True)
            ):
                assert seed < 6300000 and sub in (1, 2)
                records.append(
                    {
                        "group": identity({"seed": str(seed)}),
                        "run": f"develop.{phase}.{seed}.{sub}",
                        "evidence": store.put(
                            canonical({"source": source, "table": phase, "row": i})
                        ),
                    }
                )
    return records


def change_points(before, after):
    """Expose the offset behind each loss, including partially successful starts."""
    points = {
        "old_three": int(all(r["ok"] == "1" for r in before)),
        "new_three": int(all(r["ok"] == "1" for r in after)),
    }
    for tag, x, y in zip(("nominal", "minus", "plus"), before, after, strict=True):
        points["lost_" + tag] = int(x["ok"] == "1" and y["ok"] != "1")
        points["new_limit_" + tag] = int(x["safe"] != "0" and y["safe"] == "0")
        points["new_invalid_" + tag] = int(
            x["restored"] != "0" and y["restored"] == "0"
        )
    return points


def audit(folder, store, *, verified=False, details=None):
    if not verified:
        check_all(folder)
        check_all(folder, nominee=True)
    data = defaultdict(lambda: defaultdict(list))
    for r in rows(folder, "live.csv") + rows(folder, "live_nominee.csv"):
        data[int(r["sub"]), r["seed"]][r["method"]].append(r)

    def manifest(paths):
        return canonical(
            {str(p.relative_to(HERE.parent)): store.put(p.read_bytes()) for p in paths}
        )

    config = contract() | {"revision": revision("old")}
    code = manifest(
        [
            HERE / f"thumb_{name}.py"
            for name in (
                "room_live",
                "room_policy",
                "room_motion",
                "room_compact",
                "relook_rust",
                "relook_online",
                "relook_actions",
                "relook_grasp",
                "relook_data",
                "relook_reflex",
                "relook_pair",
            )
        ]
        + [HERE / "relook_policy.py"]
    )
    base = {
        "skill": code,
        "model": manifest(
            [
                PREVIOUS / "policy.json",
                REPORT / "policy.json",
                HERE.parent / "controls/thumb_relook_grasp.json",
            ]
        ),
        "memory": canonical({"method": "old"}),
        "planner": None,
        "arbiter": (HERE.parent / "deploy/thumb_gate/src/lib.rs").read_bytes(),
        "verifier": manifest(
            [
                HERE / "thumb_trials.py",
                HERE / "thumb_pause_data.py",
                HERE / "thumb_relook_grasp.py",
            ]
        ),
        "monitor": (HERE / "thumb_pause_online.py").read_bytes(),
    }
    start = store.publish(config, base)
    developed = practice(folder, store)
    algorithm = manifest(
        [
            HERE / f"thumb_room_{name}.py"
            for name in ("search", "rank", "grid", "sim", "policy")
        ]
    )
    policy_id = store.put((folder / "policy.json").read_bytes())
    results = []
    for sub in SUBSTEPS:
        h = History(
            store,
            FRAMEWORK / "target/release/weftlark-learn",
            subject=PLAN["subject"],
            world="simulation",
            domain=canonical({"scope": PLAN["scope"], "sub": sub}),
        )
        parent = h.append(
            h.packet(
                "seed",
                start,
                previous=None,
                actor="offline.fixture",
                reason=b"Local release used on matched starts",
            )
        )
        pairs = [(seed, value) for (step, seed), value in data.items() if sub == step]
        holdout = [identity({"seed": seed}) for seed, _ in pairs]
        assert len(set(holdout)) == len(holdout) and len(holdout) > 0
        assert not {r["group"] for r in developed}.intersection(holdout)
        for name in PLAN["proposals"]:
            memory = canonical({"method": name, "policy": policy_id})
            candidate = store.publish(
                config | {"revision": revision(name)},
                base | {"memory": memory},
                parent=start,
            )
            change = h.propose(
                parent,
                candidate,
                part="memory",
                author="hand.practice",
                method=algorithm,
                practice=developed,
                plan=canonical(PLAN),
                holdout=holdout,
            )
            trials = []
            for group, (seed, cases) in zip(holdout, pairs, strict=True):
                before, after = cases["old"], cases[name]
                item = {"group": group, "finding": finding(before, after)}
                if details is not None:
                    points = change_points(before, after)
                    violation = any(
                        v for k, v in points.items() if not k.endswith("_three")
                    )
                    assert violation == (item["finding"] == "fail")
                    details.append(
                        {
                            "sub": sub,
                            "seed": seed,
                            "method": name,
                            "verdict": item["finding"],
                            **points,
                        }
                    )
                for role, values in (("before", before), ("after", after)):
                    policy = values[0]["method"]
                    item[role] = {
                        "run": f"comparison.{policy}.{seed}.{sub}",
                        "evidence": h.store({"observations": values}),
                    }
                trials.append(item)
            counts = dict(Counter(t["finding"] for t in trials))
            review = h.review(
                change,
                reviewer="hand.offline.check",
                trials=trials,
                report=(folder / "paired.csv").read_bytes(),
            )
            packet = h.packet(
                "promote",
                candidate,
                previous=parent,
                review=review,
                actor="offline.fixture",
                reason=b"Check pointwise retention in simulation",
            )
            try:
                decide(h.checker, packet)
                verdict = "accepted"
            except Refusal as exc:
                verdict = str(exc)
            expected = (
                "regression"
                if "fail" in counts
                else ("insufficient_evidence" if "unknown" in counts else "accepted")
            )
            assert verdict == expected, (sub, name, counts, verdict)
            assert len(h.history()) == 1 and identity(h.history()[0]) == parent
            results.append(
                {
                    "sub": sub,
                    "method": name,
                    "practice_runs": len(developed),
                    "paired": len(pairs),
                    "base": start,
                    "candidate": candidate,
                    "change": change,
                    "review": review,
                    "findings": counts,
                    "rust": verdict,
                    "selected": parent,
                    "installed": False,
                }
            )
    return {"plan": PLAN, "checks": results}


def record(folder, out, *, verified=False):
    details = []
    with tempfile.TemporaryDirectory() as tmp:
        report = audit(folder, Archive(tmp), verified=verified, details=details)
    (out / "learning.json").write_text(json.dumps(report, indent=2) + "\n")
    write_csv(out / "retention.csv", details)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    for row in record(a.folder, a.folder)["checks"]:
        print(row["sub"], row["method"], row["findings"], row["rust"])
