"""Weftlark Learning 1: try changing a memory, retain matched failures, install nothing."""

import json
import os
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from thumb_defer_live import PROFILES, TRANSFER
from thumb_defer_source import ROOM
from thumb_relook_audit import rows
from thumb_relook_data import PREVIOUS, REPORT

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("WEFTLARK_ROOT", HERE.parents[1] / "weftlark")).resolve()
sys.path.insert(0, str(ROOT))
from weftlark.learning import History, decide, identity
from weftlark.lock import Archive, Refusal, canonical

# isort: split
# Load the requested package first. The older bridge also adds a default path.
from thumb_relook_bridge import contract
from thumb_room_learning import change_points, finding

SCOPES = {"baseline": ("gain", "excluded"), "original": ("practiced", "camera")}
PLAN = {
    "study": "632 new grips. Pointwise retention at 0, -1, +1 mm/s after choosing a single plan.",
    "subject": "wave.01.right",
    "domain": "one held start, separate review per integrator step and time agreement",
    "before": {"baseline": "immediate options", "original": "required +10 ms, options"},
    "changes": SCOPES,
    "fail": "any previous success lost, or new physical limit violation or new invalid handoff at any speed",
    "unknown": "veto at either side if no failure already applies",
    "scope": "offline comparison only, no adoption",
}


def revision(name):
    n = (
        301 + TRANSFER.index(name)
        if name in TRANSFER
        else 201 + list(PROFILES).index(name)
    )
    return f"v2.{n}"


def sources(folder, archive):
    """Single names within each package. Avoid machine paths in the evidence."""
    source = archive.put(
        canonical(
            {
                name: archive.put((folder / name).read_bytes())
                for name in (
                    "practice.npz",
                    "practice_view.npz",
                    "cal.npz",
                    "cal_view.npz",
                    "folds.npz",
                    "transfer_practice.npz",
                    "transfer_cal.npz",
                )
            }
        )
    )
    records = []
    for key in ("practice", "cal"):
        with np.load(folder / f"{key}.npz") as d:
            for i, (seed, sub) in enumerate(zip(d["seed"], d["sub"], strict=True)):
                assert seed < 6320000 and sub in (1, 2)
                records.append(
                    {
                        "group": identity({"seed": str(seed)}),
                        "run": f"practice.{key}.{seed}.{sub}",
                        "evidence": archive.put(
                            canonical({"table": key, "row": i, "source": source})
                        ),
                    }
                )
    return records


def commits(folder, archive):
    def package(*names):
        return canonical(
            {k: archive.put((HERE / (k + ".py")).read_bytes()) for k in names}
        )

    shared = {
        "skill": package(
            "thumb_defer_live",
            "thumb_defer_render",
            "thumb_defer_source",
            "thumb_defer_sim",
            "thumb_defer_policy",
            "thumb_defer_transfer",
            "thumb_room_live",
            "thumb_room_policy",
            "thumb_room_motion",
            "thumb_relook_rust",
            "thumb_relook_online",
            "thumb_relook_grasp",
            "thumb_relook_pair",
            "thumb_relook_data",
            "thumb_relook_reflex",
            "relook_policy",
        ),
        "model": canonical(
            {
                p.name: archive.put((p / "policy.json").read_bytes())
                for p in (ROOM, REPORT, PREVIOUS)
            }
            | {
                "regrip": archive.put(
                    (HERE.parent / "controls/thumb_relook_grasp.json").read_bytes()
                )
            }
        ),
        "planner": None,
        "arbiter": (HERE.parent / "deploy/thumb_gate/src/lib.rs").read_bytes(),
        "verifier": package(
            "thumb_trials",
            "thumb_pause_data",
            "thumb_defer_audit",
            "thumb_defer_evidence",
            "thumb_defer_memory",
            "thumb_defer_window",
        ),
        "monitor": package("thumb_pause_online", "thumb_relook_grasp"),
    }
    learned = {
        "baseline": "policy",
        "excluded": "excluded",
        "gain": "policy",
        "practiced": "transfer",
        "camera": "transfer",
    }

    def publish(name, parent=None):
        spec = {"policy": name, "plan": archive.put(canonical(PLAN))}
        if name in learned:
            spec["weights"] = archive.put(
                (folder / (learned[name] + ".json")).read_bytes()
            )
        cfg = contract() | {"revision": revision(name)}
        return archive.publish(cfg, shared | {"memory": canonical(spec)}, parent=parent)

    method = package(
        "thumb_defer_fit",
        "thumb_defer_folds",
        "thumb_defer_transfer",
        "thumb_defer_compare",
    )
    return publish, method


def review(folder, archive, report):
    live = defaultdict(lambda: defaultdict(list))
    for file in ("live.csv", "live_transfer.csv"):
        for row in rows(folder, file):
            if row["status"] != "second_grip":
                live[int(row["sub"]), row["seed"]][row["profile"]].append(row)
    publish, method = commits(folder, archive)
    development = sources(folder, archive)
    invalid_example = None
    checks = []
    detail = []
    for before, candidates in SCOPES.items():
        original = publish(before)
        for sub in (1, 2, 4):
            fixture = History(
                archive,
                ROOT / "target/release/weftlark-learn",
                subject=PLAN["subject"],
                world="simulation",
                domain=canonical({"task": before, "sub": sub, "study": PLAN["domain"]}),
            )
            parent = fixture.append(
                fixture.packet(
                    "seed",
                    original,
                    previous=None,
                    actor="offline.fixture",
                    reason=b"Matched time requirement in simulation",
                )
            )
            cases = [
                (seed, entries) for (step, seed), entries in live.items() if step == sub
            ]
            holdout = [identity({"seed": seed}) for seed, _ in cases]
            assert len(set(holdout)) == len(holdout) > 0
            assert not set(holdout).intersection(r["group"] for r in development)
            for name in candidates:
                candidate = publish(name, original)
                change = fixture.propose(
                    parent,
                    candidate,
                    part="memory",
                    author="hand.practice",
                    method=method,
                    practice=development,
                    plan=canonical(PLAN),
                    holdout=holdout,
                )
                trials = []
                for group, (seed, observed) in zip(holdout, cases, strict=True):
                    a, b = observed[before], observed[name]
                    result = finding(a, b)
                    points = change_points(a, b)
                    assert (result == "fail") == any(
                        v for k, v in points.items() if not k.endswith("_three")
                    )
                    detail.append(
                        {
                            "seed": seed,
                            "sub": sub,
                            "base": before,
                            "candidate": name,
                            "result": result,
                            **points,
                        }
                    )
                    item = {"group": group, "finding": result}
                    for role, observations in (("before", a), ("after", b)):
                        profile = observations[0]["profile"]
                        item[role] = {
                            "run": f"held.{profile}.{seed}.{sub}",
                            "evidence": fixture.store({"observations": observations}),
                        }
                    trials.append(item)
                counts = dict(Counter(x["finding"] for x in trials))
                check = fixture.review(
                    change, reviewer="hand.offline.check", trials=trials, report=report
                )
                probe = fixture.packet(
                    "promote",
                    candidate,
                    previous=parent,
                    review=check,
                    actor="offline.fixture",
                    reason=b"Independent pointwise comparison. No live switch.",
                )
                try:
                    decide(fixture.checker, probe)
                    outcome = "accepted"
                except Refusal as exc:
                    outcome = str(exc)
                expected = (
                    "regression"
                    if "fail" in counts
                    else "insufficient_evidence"
                    if "unknown" in counts
                    else "accepted"
                )
                assert outcome == expected, (name, sub, outcome, counts)
                if invalid_example is None:
                    # Negative control. Corrupt only the claimed partition
                    # of an isolated proposal. No trial outcome is changed.
                    wrong = fixture.propose(
                        parent,
                        candidate,
                        part="memory",
                        author="hand.practice",
                        method=method,
                        practice=[
                            development[0] | {"group": holdout[0]},
                            *development[1:],
                        ],
                        plan=canonical(PLAN),
                        holdout=holdout,
                    )
                    test = fixture.review(
                        wrong,
                        reviewer="hand.offline.check",
                        trials=trials,
                        report=report,
                    )
                    faulty = fixture.packet(
                        "promote",
                        candidate,
                        previous=parent,
                        review=test,
                        actor="offline.fixture",
                        reason=b"Negative test of a training group in the holdout",
                    )
                    try:
                        decide(fixture.checker, faulty)
                    except Refusal as exc:
                        invalid_example = {
                            "synthetic_overlap": str(exc),
                            "installed": False,
                        }
                    assert (
                        invalid_example
                        and invalid_example["synthetic_overlap"] == "invalid_split"
                    )
                assert (
                    len(fixture.history()) == 1
                    and identity(fixture.history()[0]) == parent
                )
                checks.append(
                    {
                        "baseline": before,
                        "method": name,
                        "sub": sub,
                        "paired": len(cases),
                        "practice_rows": len(development),
                        "practice_groups": len({k["group"] for k in development}),
                        "parent": parent,
                        "base": original,
                        "candidate": candidate,
                        "change": change,
                        "review": check,
                        "findings": counts,
                        "rust": outcome,
                        "installed": False,
                    }
                )
    return {"plan": PLAN, "checks": checks, "negative_control": invalid_example}, detail


def record(folder, out):
    from thumb_defer_evidence import table

    with tempfile.TemporaryDirectory(prefix="held-review-") as tmp:
        result, details = review(
            folder, Archive(tmp), (out / "summary.json").read_bytes()
        )
    (out / "learning.json").write_text(json.dumps(result, indent=2) + "\n")
    table(out / "retention.csv", details)
    return result
