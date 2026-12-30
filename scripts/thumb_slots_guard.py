"""Synthetic Use 2 records. No inferred control grant, actuator or historical upgrade.

The offer is understood by a local adapter. Both framework readers see only its
finding and evidence identity. They cannot infer an offered set from a deadline.
"""

import argparse
import csv
import hashlib
import io
import json
import os
import subprocess
import sys
from pathlib import Path

from thumb_slots_claims import DEST, NAME, review, verify

CORE = "4f6a33b8ce8f8643c94a452f8c6b3e45b5125e70"
SPEC = "55ec57a9253d72d6ba73b212fe7fe821695d005e"
SOURCES = {
    "src/usage.rs": "98e6932bade8eea806afac80fb9fcfe1c34140ecc44e8e4429546eddb2c931a3",
    "src/lib.rs": "723efc17ae356eb7a6e49dedc70b16fd649b4a3d4a179d4c2e9a71f953a4b164",
    "crates/wire/src/usage.rs": "5c3631922997358e2f62cda727f42b18d75d8cd41ea2c6b0f559f3b874a1cb15",
    "crates/wire/src/bin/weftlark-use.rs": "7e4355ae8e37df19f5e236f5a9a2f105d241f4072bb7fe8eb4b76b0c80798a5d",
    "examples/lifecycle_peer.py": "cfed5acab2ac4e688f2cb7f67c194e3a08e22a6c28077b6e7948d187daf7e9d9",
    "protocol/use2.json": "eac812b309acd2929ce641453a8bfb66573648cb910f172136b3723652da3ac7",
}
TICK = 1_000_000
R = 100 * TICK  # Synthetic origin. Only the offset is shared with the physics excerpt.
END = R + 25 * TICK
FILES = ("use2.jsonl", "use2.csv")
# Each row is a separate test. No missing action receipt is synthesized.
CASES = (
    ("first", 0, "pass", "ok", None),
    ("second", 20, "pass", "ok", None),
    ("time_only", 10, "pass", "ok", None),
    ("interior", 10, "fail", "blocked", "slot"),
    ("unmeasured", 1, "fail", "blocked", "slot"),
    ("already_chosen", 20, "fail", "blocked", "slot"),
    ("old_offer", 0, "fail", "blocked", "slot"),
    ("other_tick", 10, "fail", "blocked", "slot"),
    ("phase_unknown", 20, "unknown", "unproved", "slot"),
    ("missing_choice", 0, "unknown", "unproved", "slot"),
    ("late", 0, "fail", "stale", "cue"),
    ("withdrawn", 20, "fail", "revoked", None),
    ("restored", 0, "fail", "guard_lost", "authority"),
    ("polling", 0, "unknown", "guard_indirect", "authority"),
    ("history_gap", 20, "unknown", "guard_gap", "authority"),
    ("edge", 20, "unknown", "guard_uncovered", "authority"),
)


def encode(x):
    return json.dumps(
        x, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def seal(x):
    return hashlib.sha256(encode(x)).hexdigest()


def slot(plan, local, cue):
    """One local snapshot at the arbiter. No access to the physical scores."""
    if local["consumed"] is True or cue["offer"] != seal(plan):
        return "fail"
    if type(cue["ms"]) is not int or cue["ms"] not in plan["ticks_ms"]:
        return "fail"
    if local["phase_origin_ns"] is None:
        return "unknown"
    if (
        local["phase_origin_ns"] != plan["origin_ns"]
        or int(local["received_ns"]) != int(plan["origin_ns"]) + cue["ms"] * TICK
    ):
        return "fail"
    if local["consumed"] is not False:
        return "unknown"
    return "pass"


def sample(case, k):
    origin = R + k * TICK
    at = origin + (1 if case == "late" else 0)
    run = "example." + case
    plan = {
        "run": run,
        "generation": 1,
        "resource": "wave.right",
        "task": "cue",
        "controller": "options",
        "clock": "sim",
        "epoch": 1,
        "phase": "before_release",
        "origin_ns": str(R),
        "ticks_ms": [0, 20],
        "selected_by": "supervisor",
        "uses": 1,
    }
    cue = {
        "offer": seal(plan | {"generation": 0}) if case == "old_offer" else seal(plan),
        "ms": 0 if case == "other_tick" else k,
    }
    # This is a test input to the local single-use check, not a persistent store.
    local = {
        "consumed": None if case == "missing_choice" else case == "already_chosen",
        "phase_origin_ns": None if case == "phase_unknown" else str(R),
        "received_ns": str(origin),
    }
    facts = {
        "cue": (cue, "pass", origin, origin + 1),
        "profile": ({"offer": seal(plan)}, "pass", at, END),
    }
    if case != "time_only":
        facts["slot"] = (
            {"cue": cue, "local": local},
            slot(plan, local, cue),
            at,
            at + 1,
        )
    requirements, records = {}, {}
    for name, (value, state, when, until) in facts.items():
        mapping = seal(
            {
                "name": name,
                "clock": "sim",
                "epoch": 1,
                "error_ns": 0,
                "until_ns": str(END),
            }
        )
        requirements[name] = {
            "source": name,
            "clock": "sim",
            "epoch": 1,
            "mapping": mapping,
            "phase": "continuous" if name == "profile" else "entry",
            "ttl_ns": str(3 * TICK),
        }
        records[name] = {
            "sample": 1,
            "evidence": seal({"at": str(when), "value": value, "source": name}),
            "mapping": mapping,
            "lower_ns": str(when),
            "upper_ns": str(when),
            "arrived_ns": str(when),
            "until_ns": str(until),
            "state": state,
        }
    guard = {
        "source": "example.writer",
        "since_ns": "0",
        "mode": "interlock",
        "contract": seal({"run": run, "scope": "synthetic.interlock"}),
    }
    intent = {
        "use": "2",
        "run": run,
        "resource": plan["resource"],
        "task": "cue",
        "seq": 1,
        "member": "hand",
        "membership": None,
        "generation": 1,
        "epoch": 1,
        "clock": "sim",
        "clock_epoch": 1,
        "pin": seal(
            {
                "fixture": True,
                "core": CORE,
                "protocol": SPEC,
                "run": run,
                "names": sorted(facts),
            }
        ),
        "plan": seal(plan),
        "action": seal({"phase": "release", "cue": cue}),
        "accepted_ns": "0",
        "deadline_ns": str(END),
        "expires_ns": str(END),
        "plan_until_ns": str(END),
        "tick_ns": str(TICK),
        "watch_ns": str(2 * TICK),
        "requirements": requirements,
        "guards": {"authority": guard},
    }
    # The test harness assumes a single simulation clock with no separate
    # upstream mapping service. Coverage is a synthetic input to the reviewer.
    pin = seal(intent)
    coverage = {
        "seal": seal({"guard": "authority", "intent": pin}),
        "basis": "directory" if case == "polling" else "monitor",
        "from_ns": "1" if case == "history_gap" else "0",
        "through_ns": str(at),
        "intact": "fail" if case == "restored" else "pass",
        "protected_until_ns": str(at if case == "edge" else at + 1),
    }
    report = coverage | {"proof": seal({"guard": guard, "test": coverage})}
    first = {
        "at_ns": str(at),
        "current": pin,
        "authority": "fail" if case == "withdrawn" else "pass",
        "bound_ns": "0",
        "facts": records,
        "coverage": {"authority": report},
    }
    packet = {"intent": intent, "first": first, "actual": None, "watch": []}
    return packet, {"plan": plan, "cue": cue, "local": local}


def check(root, packets):
    for path, expected in SOURCES.items():
        if hashlib.sha256((root / path).read_bytes()).hexdigest() != expected:
            raise ValueError(f"unexpected Use 2 source {path}")
    wire = b"".join(encode(record) + b"\n" for record in packets)

    def run(argv):
        data = subprocess.run(
            argv, input=wire, stdout=subprocess.PIPE, cwd=root, check=True
        )
        return [json.loads(line) for line in data.stdout.splitlines()]

    rust = run([root / "target/release/weftlark-use", "--use2"])
    peer = run([sys.executable, "-B", root / "examples/lifecycle_peer.py", "use2"])
    if encode(rust) != encode(peer) or len(rust) != len(packets):
        raise ValueError("the two Use 2 readers disagree")
    return rust


def build(folder, root):
    requests, inputs = zip(*(sample(key, k) for key, k, *_ in CASES), strict=True)
    reviewed = check(root, requests)
    # Load outcomes only after all decisions have been made, as an illustration.
    record = json.loads((folder / NAME).read_bytes())
    verify(record)
    rows, lines = [], []
    for spec, packet, example, decision in zip(
        CASES, requests, inputs, reviewed, strict=True
    ):
        key, k, grade, reason, which = spec
        if decision["error"] or decision["watch"]:
            raise ValueError((key, decision))
        r = decision["first"]
        if (r["verdict"], r["reason"], r["condition"]) != (grade, reason, which):
            raise ValueError((key, r, spec))
        if decision["actual"] != {"state": "unknown", "reason": "unobserved"}:
            raise ValueError("no write has been observed")
        rows.append(
            {
                "test": key,
                "ms": k,
                "slot": packet["first"]["facts"]
                .get("slot", {})
                .get("state", "omitted"),
                "open": int(r["open"]),
                "review": grade,
                "reason": reason,
                "condition": which,
                "write": decision["actual"]["state"],
                "independent_6320047_at_requested_ms": review(
                    record["cases"]["6320047"], "options", [k]
                ),
            }
        )
        lines.append(
            encode(
                {
                    "test": key,
                    "synthetic": True,
                    "domain": example,
                    "packet": packet,
                    "expected": decision,
                }
            )
        )
    buf = io.StringIO()
    writer = csv.DictWriter(buf, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return b"\n".join(lines) + b"\n", buf.getvalue().encode()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", nargs="?", type=Path, default=DEST)
    parser.add_argument("--verify", action="store_true")
    a = parser.parse_args()
    root = Path(os.environ["WEFTLARK_ROOT"]).resolve()
    for name, payload in zip(FILES, build(a.folder, root), strict=True):
        path = a.folder / name
        if a.verify:
            if path.read_bytes() != payload:
                raise ValueError(f"changed review in {name}")
        else:
            path.write_bytes(payload)
    print(len(CASES), "synthetic Use 2 inputs, Rust and Python agree")
