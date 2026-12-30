"""Offline Capability 1 tests for three different questions about the same hand.

Only the 634 simulation record can answer the questions. No installed behavior,
motion command, deployment latency, or state estimate is produced here.
"""

import json
import os
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("WEFTLARK_ROOT", HERE.parents[1] / "weftlark")).resolve()
sys.path.insert(0, str(ROOT))
from weftlark.capability import identity, reply
from weftlark.lock import canonical, digest

SCHEMAS = {
    "hold": "Keep measured bilateral support through R+20 ms. No launch claim.",
    "five": "Complete the spin at 0,5,10,15,20 ms for 0,-1,+1 mm/s each.",
    "dense": "Complete the spin at all 21 integer ticks for 0,-1,+1 mm/s each.",
    "memory": "One exact choice of downstream correction in a replay fixture.",
}
# Dependencies are reads of a sealed simulation record. The instantaneous
# checks do not model the latency of computing the motion or playing it back.
PERIOD = "1000000"


def count(n):
    return {"minimum": ["held_cases", 0, n]}


def port(name):
    return {
        "interface": "review." + name,
        "revision": "v1",
        "mode": "offline",
        "frame": "wave.01.right",
        "unit": "indexed.simulation",
        "result": "observed",
        "on_loss": "unknown",
        "schema": digest(SCHEMAS[name].encode("ascii")),
    }


def need(name, n=None):
    return {
        "port": port(name),
        "kinds": ["memory" if name == "memory" else "behavior"],
        "period_ns": PERIOD,
        "within_ns": "0",
        "limits": {} if n is None else count(n),
    }


def record(sub, arm, n, counts, evidence, weights):
    """Domains express historical counts within one step and one finite cohort."""
    scope = {
        "world": "simulation",
        "host": "hand.audit",
        "clock": "sealed",
        "epoch": 1,
        "context": identity({"sub": sub, "n": n, "cohort": evidence}),
    }
    chosen = identity({"fixture": "634", "arm": arm, "corrector": weights})
    offers, checks = {}, {}
    for name in SCHEMAS:
        choice = chosen if name == "memory" else None
        consumes = name in ("five", "dense")
        source = (
            weights
            if choice
            else digest((HERE / "thumb_signal_evidence.py").read_bytes())
        )
        offer = {
            "kind": need(name)["kinds"][0],
            "port": port(name),
            "entry": "audit." + name,
            "implementation": source,
            "selection": choice,
            "calibration": None,
            "period_ns": PERIOD,
            "delay_ns": "0",
            "rated": {} if choice else count(n),
            "resources": ["hand.record"] if name == "hold" else [],
            "requires": {"grip": need("hold", n), "pulse": need("memory")}
            if consumes
            else {},
        }
        offers[name] = offer
        checks[name] = {
            "scope": identity(scope),
            "offer": identity({"id": name, "offer": offer}),
            "selection": choice,
            "evidence": evidence,
            "status": "pass",
            "from_ns": "0",
            "until_ns": "1",
            "available": {} if choice else count(counts[name]),
        }
    return {
        "capability": "1",
        "scope": scope,
        "at_ns": "0",
        "goal": need("hold", n),
        "offers": offers,
        "checks": checks,
        "busy": [],
        "budget": 16,
    }


def questions(base, n, counts):
    """Each change is isolated. Threshold at the observed count is a boundary test."""
    for name in ("hold", "five", "dense"):
        yield (
            name,
            base | {"goal": need(name, n)},
            None if counts[name] == n else "limits",
        )
    if counts["hold"] != n:
        return
    at_limit = base | {"goal": need("dense", counts["dense"])}
    yield "measured", at_limit, None
    yield "one_more", base | {"goal": need("dense", counts["dense"] + 1)}, "limits"
    for case, reason in (
        ("support_only", "missing"),
        ("other_selection", "unselected"),
        ("different_weights", "changed"),
        ("expired", "expired"),
        ("busy", "busy"),
        ("no_review", "unchecked"),
    ):
        q = deepcopy(at_limit)
        if case == "support_only":
            del q["offers"]["dense"], q["checks"]["dense"]
        if case == "other_selection":
            q["checks"]["memory"]["selection"] = None
        if case == "different_weights":
            q["offers"]["memory"]["implementation"] = digest(b"another pulse")
        if case == "expired":
            q["at_ns"] = "1"
        if case == "busy":
            q["busy"] = ["hand.record"]
        if case == "no_review":
            q["checks"]["hold"]["status"] = "unknown"
        yield case, q, reason


def compare(cases):
    rows = [canonical(snap) for _, snap, _ in cases]
    probe = subprocess.run(
        [ROOT / "target/release/weftlark-capability"],
        input=b"\n".join(rows) + b"\n",
        check=True,
        capture_output=True,
    )
    decisions = {}
    for (name, _, reason), row, raw in zip(
        cases, rows, probe.stdout.splitlines(), strict=True
    ):
        result = reply(row)
        if canonical(result) != canonical(json.loads(raw)):
            raise ValueError(("Rust and Python disagree", name))
        assert result["error"] == (None if reason is None else "unavailable")
        assert result["reasons"] == ([] if reason is None else [reason])
        plan = result["plan"]
        if reason is None:
            assert result["plan_id"] == identity(plan)
            chain = [s["provider"] for s in plan["steps"]]
            want = (
                [name]
                if name == "hold"
                else ["dense" if name == "measured" else name, "hold", "memory"]
            )
            assert chain == want
        else:
            assert plan is None and result["plan_id"] is None
        decisions[name] = {"request": digest(row), "response": result}
    return decisions


def audit(folder, out, d, keep):
    """Read only the original hold and full-turn outcomes, never fit to them."""
    from thumb_signal_trials import ARMS, eligible

    evidence = digest((out / "summary.json").read_bytes())
    weights = digest((folder / "pulse.json").read_bytes())
    result = {
        "scope": "Offline finite cohort. Fixture selections only.",
        "schemas": SCHEMAS,
        "cases": [],
    }
    assert list(d["clocks"])[-1] == 20
    h = d["hold"][:, -1]
    held = (h[:, 0] > 0.02) & (h[:, 3] == 1) & (h[:, 6] == 20)
    passed = eligible(d)
    for sub in (1, 2, 4):
        ix = d["sub"] == sub
        n = int(ix.sum())
        assert n > 0
        for m, arm in enumerate(ARMS):
            counts = {
                "hold": int(held[ix].sum()),
                "five": int(passed[ix, m].sum()),
                "dense": int(keep[ix, m].sum()),
            }
            assert 0 <= counts["dense"] <= counts["five"] <= counts["hold"] <= n
            base = record(sub, arm, n, counts, evidence, weights)
            decisions = compare(list(questions(base, n, counts)))
            result["cases"].append(
                {
                    "sub": sub,
                    "arm": arm,
                    "n": n,
                    "counts": counts,
                    "snapshot": base,
                    "decisions": decisions,
                }
            )
    (out / "capability.json").write_text(json.dumps(result, indent=2) + "\n")
