"""Use Weftlark Learning 1 to distinguish a practiced policy from adoption.

An isolated offline audit only. A paired historical loss is a counterexample
to strict pointwise preservation even if total performance has improved.
"""

import argparse
import json
import tempfile
from collections import Counter
from pathlib import Path

from thumb_relook_audit import rows
from thumb_relook_bridge import FRAMEWORK, HERE, contract
from thumb_relook_data import REPORT
from thumb_relook_rust import PROFILES
from thumb_relook_value import POLICIES, selected, summarize
from weftlark.learning import History, decide, identity
from weftlark.lock import Archive, Refusal, canonical

PLAN = {
    "use": "offline checker exercise only, one independent history per integration setting",
    "group": "seed, independent of substeps and program",
    "pair": ["early_motor", "value_motor"],
    "scope": "6260000 series, predicted wait above 89 ms before any intervention",
    "fail": "lose a completed spin, add an invalid release or add a constraint failure",
    "unknown": "either a veto or an unverified result, unless a failure already applies",
    "pass": "all other paired comparisons",
    "selection": "never install, check proposal and leave the original isolated history unchanged",
}


def finding(before, after):
    if (before["ok"] == "1" and after["ok"] != "1") or any(
        before[k] != "0" and after[k] == "0" for k in ("restored", "safe")
    ):
        return "fail"
    if "unknown" in (before["outcome"], after["outcome"]):
        return "unknown"
    return "pass"


def check(folder, store, sub, outcomes):
    h = History(
        store,
        FRAMEWORK / "target/release/weftlark-learn",
        subject="wave.01.right",
        world="simulation",
        domain=canonical({"profile": "cue.spin", "sub": sub, "scope": PLAN["scope"]}),
    )

    def manifest(files):
        return canonical({p.name: store.put(p.read_bytes()) for p in files})

    config = contract()
    start, proposal = PLAN["pair"]
    config["revision"] = f"v2.{PROFILES.index(start) + 1}"
    fixed = {
        "skill": manifest(
            [
                HERE / f"thumb_relook_{name}.py"
                for name in (
                    "online",
                    "rust",
                    "cue",
                    "motor",
                    "value",
                    "grasp",
                    "actions",
                )
            ]
        ),
        "model": manifest([folder / "cue.json", folder / "motor.json"]),
        "memory": canonical({"sampling": "always_when_ready"}),
        "planner": None,
        "arbiter": (HERE.parent / "deploy/thumb_gate/src/lib.rs").read_bytes(),
        "verifier": manifest([HERE / "thumb_trials.py", HERE / "thumb_pause_data.py"]),
        "monitor": (HERE / "thumb_pause_online.py").read_bytes(),
    }
    base = store.publish(config, fixed)
    parent = h.append(
        h.packet(
            "seed",
            base,
            previous=None,
            actor="offline.fixture",
            reason=b"Comparison of seven strike choices after a release cue",
        )
    )
    candidate = store.publish(
        config | {"revision": f"v2.{PROFILES.index(proposal) + 1}"},
        fixed | {"memory": (folder / "value.json").read_bytes()},
        parent=base,
    )
    training = manifest(
        [folder / f for f in ("value_inputs.npz", "cue_rust.csv", "motor_rust.csv")]
    )
    training_id = store.put(training)
    practice = []
    for file, mode in (("cue", "cue_blind"), ("motor", "early_motor")):
        for i, r in enumerate(rows(folder, file + "_rust.csv")):
            if r["policy"] != mode or r["sub"] == "4" or not r["risk"]:
                continue
            practice.append(
                {
                    "group": identity({"seed": r["seed"]}),
                    "run": f"development.{mode}.{r['seed']}.{r['sub']}",
                    "evidence": h.store({"sources": training_id, "row": i, "data": r}),
                }
            )
    paired = [(c, g[1], g[2]) for c, g in outcomes if c[3] == sub]
    holdout = [identity({"seed": str(c[0])}) for c, _, _ in paired]
    change = h.propose(
        parent,
        candidate,
        part="memory",
        author="hand.practice",
        method=(HERE / "thumb_relook_value.py").read_bytes(),
        practice=practice,
        plan=canonical(PLAN),
        holdout=holdout,
    )
    trials = []
    for group, (_, a, b) in zip(holdout, paired, strict=True):
        assert (a["policy"], b["policy"]) == (start, proposal)
        record = {"group": group, "finding": finding(a, b)}
        for name, r in (("before", a), ("after", b)):
            record[name] = {
                "run": f"comparison.{r['policy']}.{r['seed']}.{sub}",
                "evidence": h.store(r),
            }
        trials.append(record)
    counts = dict(Counter(r["finding"] for r in trials))
    review = h.review(
        change,
        reviewer="hand.offline.check",
        report=(folder / "value.csv").read_bytes(),
        trials=trials,
    )
    packet = h.packet(
        "promote",
        candidate,
        previous=parent,
        review=review,
        actor="offline.fixture",
        reason=b"Dry run of the pointwise comparison",
    )
    try:
        decide(h.checker, packet)
        verdict = "accepted"
    except Refusal as e:
        verdict = str(e)
    expected = (
        "regression"
        if "fail" in counts
        else ("insufficient_evidence" if "unknown" in counts else "accepted")
    )
    assert verdict == expected
    assert len(h.history()) == 1 and identity(h.history()[0]) == parent
    return {
        "sub": sub,
        "study_only": True,
        "practice_runs": len(practice),
        "paired": len(paired),
        "base": base,
        "candidate": candidate,
        "change": change,
        "review": review,
        "findings": counts,
        "rust": verdict,
        "selected": parent,
        "installed": False,
    }


def audit(folder, store):
    stats = list(summarize(folder))
    assert rows(folder, "value.csv") == [
        {k: str(v) for k, v in r.items()} for r in stats
    ]
    data = rows(folder, "value_rust.csv")
    n = len(POLICIES)
    groups = list(
        zip(selected(), (data[i : i + n] for i in range(0, len(data), n)), strict=True)
    )
    return {
        "plan": PLAN,
        "checks": [check(folder, store, sub, groups) for sub in (1, 2, 4)],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path, nargs="?", default=REPORT)
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        out = audit(args.folder, Archive(temp))
    (args.folder / "learning.json").write_text(json.dumps(out, indent=2) + "\n")
    for item in out["checks"]:
        print(item["sub"], item["findings"], item["rust"])
