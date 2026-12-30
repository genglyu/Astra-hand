"""A supplementary simulation of the last gate on the release tick.

The externally chosen tick is necessary. A second guard can still say no.
One simulation clock, no physical actuator and no extrapolation of pad load.
"""

import argparse
import gzip
import json
import os
import subprocess
import sys
import tempfile
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("WEFTLARK_ROOT", HERE.parents[1] / "weftlark")).resolve()
sys.path.insert(0, str(ROOT))
from examples.lifecycle_peer import reply
from weftlark.lock import Archive, canonical, digest, verify

# isort: split
import thumb_relook_online as online
import thumb_relook_rust as port
from thumb_defer_fit import sha
from thumb_defer_live import HeldPort, execute
from thumb_defer_source import ROOM
from thumb_pause_online import Veto
from thumb_relook_audit import rows
from thumb_relook_bridge import contract, ns
from thumb_relook_data import PREVIOUS, REPORT
from thumb_relook_grasp import H
from thumb_room_census import SUBSTEPS
from thumb_room_live import digest as array_digest
from thumb_room_policy import frozen
from thumb_signal_live import SAMPLE
from thumb_signal_trials import DEST, pairs
from thumb_slots_fit import SLOTS, load
from thumb_slots_live import Appointment, Suggest

TICK = 1_000_000
DEADLINE = ns(2002)
BINARY = ROOT / "target/release/weftlark-use"
FAULTS = {
    "normal": "ok",
    "old_cue": "stale",
    "load_unknown": "unproved",
    "no_bound": "unbounded",
    "one_tick": "expired",
    "withdraw": "ok",
}
PIN = "5799c4bb3d83c341eb3f3144d5fffab7b86b0bb4"
PROTOCOL = "f58bbd0e96119b7b6fbc203dc8cec2d3dd7fe15f"
SOURCES = {
    "src/lib.rs": "e32e724a2c1a9b96f892aa110f3f40603f2272f577648bbac5e5540f2729c657",
    "src/usage.rs": "31aaa86adebb9c6c6d7d07a5969bca8aa0e7c3d32a757875854fc242eeda1c09",
    "protocol/use.json": "310a79672ce656d75cf2b66225f5450004fc652e1d476e9a8a909c718803e7d6",
    "examples/lifecycle_peer.py": "b024eec67852a4a4c7d6e82f93b752410570b61c43f1bf3fdc69c44b8bed4fdc",
}


def review(packet):
    raw = canonical(packet)
    got = json.loads(
        subprocess.run(
            [BINARY], check=True, input=raw + b"\n", capture_output=True
        ).stdout
    )
    if got["error"] or canonical(got) != canonical(reply("use", raw)):
        raise ValueError(("invalid or inconsistent use decision", got))
    return got


def seal(x):
    return digest(canonical(x))


def files(*names):
    return canonical({name: sha(HERE / f"{name}.py") for name in names})


def components(folder, gate):
    # Bind the loaded executables and behavior components, not a mutable branch.
    skill = {
        "skill": files(
            "thumb_slots_live",
            "thumb_slots_fit",
            "thumb_room_policy",
            "thumb_room_motion",
            "thumb_defer_sim",
        ),
        "model": canonical(
            {p.name: sha(p / "policy.json") for p in (ROOM, REPORT, PREVIOUS)}
        ),
        "memory": (folder / "offer.json").read_bytes(),
        "planner": (HERE / "thumb_slots_live.py").read_bytes(),
        "arbiter": gate.read_bytes(),
        "verifier": files("thumb_trials", "thumb_pause_data", "thumb_defer_live"),
        "monitor": files("thumb_slots_use", "thumb_signal_live", "thumb_relook_grasp"),
    }
    environment = {
        "runtime": canonical(
            {
                "framework": PIN,
                "protocol": PROTOCOL,
                "reviewer": sha(BINARY),
                "python": sys.version.split()[0],
                "plant": "mujoco.3.10.0",
            }
        ),
        "adapter": files(
            "thumb_relook_rust", "thumb_relook_online", "thumb_defer_policy"
        ),
        "plant": canonical(
            {
                "source": digest(files("hand", "thumb_spin", "thumb_trials")),
                "assets": "8007f8aba499373bf6cae0e5c2d8fd10148cae36",
            }
        ),
        "transport": b"sim.epoch1.direct.synchronous",
        "calibration": (folder / "camera.json").read_bytes(),
        "scenario": b"634.held.first.frame.replay",
    }
    return skill, environment


def prepare(archive, release, cfg, skill, env, case, first, side, fault):
    run = f"held.{case[0]}.{case[3]}.{side}.{fault}"
    scenario = canonical(
        {
            "seed": case[0],
            "sub": case[3],
            "frame": array_digest(first),
            "side": side,
            "test": fault,
            "source": digest(env["scenario"]),
        }
    )
    environment = env | {"scenario": scenario}
    pin = archive.prepare(release, cfg, environment, world="simulation", run=run)
    return archive.claim_simulation(pin, skill | environment)


def requirement(key):
    return {
        "phase": "continuous" if key == "profile" else "entry",
        "source": key,
        "clock": "sim",
        "epoch": 1,
        "ttl_ns": ns(2),
        "mapping": seal(
            {
                "identity": key,
                "clock": "sim",
                "epoch": 1,
                "error_ns": 0,
                "until_ns": DEADLINE,
            }
        ),
    }


def start(binding, t, action, tick, load_evidence, fault):
    """The right to start is valid only at the scheduled simulated instant."""
    run = binding["binding"]["run"]
    plan = seal(
        {
            "implementation": binding["binding"]["release_id"],
            "resource": "wave.right",
            "cue": tick,
        }
    )
    requirements = {k: requirement(k) for k in ("cue", "load", "profile")}
    intent = {
        "use": "1",
        "pin": binding["pin"],
        "plan": plan,
        "membership": None,
        "member": "wave.01.right",
        "run": run,
        "resource": "wave.right",
        "task": "turn",
        "generation": 1,
        "seq": t + 1,
        "action": seal(action),
        "epoch": 1,
        "clock": "sim",
        "clock_epoch": 1,
        "accepted_ns": "0",
        "expires_ns": ns(t + 2),
        "deadline_ns": DEADLINE,
        "plan_until_ns": DEADLINE,
        "tick_ns": ns(1),
        "watch_ns": ns(2),
        "requirements": requirements,
    }
    values = {"cue": tick, "load": load_evidence, "profile": binding["pin"]}
    facts = {}
    for k, req in requirements.items():
        at = t - int(k == "cue" and fault == "old_cue")
        # The installed command contract is static. Measurements and the cue
        # have no evidence for a later instant, even before a full tick elapses.
        until = DEADLINE if k == "profile" else str(at * TICK + 1)
        facts[k] = {
            "sample": at + 1,
            "evidence": seal({"at": at, "item": values[k]}),
            "mapping": req["mapping"],
            "lower_ns": ns(at),
            "upper_ns": ns(at),
            "arrived_ns": ns(at),
            "until_ns": until,
            "state": "unknown" if k == "load" and fault == "load_unknown" else "pass",
        }
    check = {
        "at_ns": ns(t),
        "current": seal(intent),
        "authority": "pass",
        "bound_ns": {"one_tick": ns(1), "no_bound": None}.get(fault, "0"),
        "facts": facts,
    }
    return {"intent": intent, "first": check, "watch": [], "actual": None}


class LastGate:
    """Checks one proposed release before invoking the unchanged Rust C3 writer."""

    def __init__(self, hand, binding, fault):
        self.hand, self.port = hand, hand.lib
        self.binding, self.fault = binding, fault
        self.release_veto, self.finish = self.port.release_veto, self.port.finish
        self.packet = self.decision = None
        self.sample = self.command = self.receipt = None
        self.at = None

    def veto(self, t, reason):
        if not self.release_veto(t):
            raise RuntimeError("unconfirmed stop of simulation")
        raise Veto(reason)

    def release_tick(self, t, enc, pressure, target, launch):
        s = self.hand
        ref = s.intercept
        if self.at is not None and t == self.at + 1:
            packet = self.packet
            packet["watch"].append(
                {
                    "at_ns": ns(t),
                    "current": seal(packet["intent"]),
                    "authority": "fail" if self.fault == "withdraw" else "pass",
                    "bound_ns": "0",
                    "facts": {"profile": packet["first"]["facts"]["profile"]},
                }
            )
            self.decision = review(packet)
            if self.decision["watch"][0]["verdict"] != "pass":
                self.veto(t, "use_watch")
        if self.at is not None or ref.review.released is None:
            return self.port.release_tick(t, enc, pressure, target, launch)

        r = s.reply + H
        self.at = t
        assert t == r + ref.review.released == s.start and not launch
        assert ref.review.trace[-1] == (t - r, 1) and t - r in SLOTS[ref.selected]
        pads = s.pad[r - 24 : t + 1, 1:]
        assert pads.min() > 0.02
        self.command = list(target.q)
        assert self.command != port.integers(s.output[t - 1]).tolist()
        self.sample = {
            "cue": {"choice": ref.selected, "ms": t - r},
            "load": {"history": array_digest(pads), "min_n": float(pads.min()).hex()},
        }
        p = self.packet = start(
            self.binding,
            t,
            self.command,
            self.sample["cue"],
            self.sample["load"],
            self.fault,
        )
        decision = review(p)
        allowed = decision["first"]["verdict"] == "pass"
        assert (
            decision["first"]["open"] and decision["actual"]["reason"] == "unobserved"
        )
        assert decision["first"]["reason"] == FAULTS[self.fault]
        if allowed:
            out = self.port.release_tick(t, enc, pressure, target, launch)
            values = list(out.command.q)
            if out.seq != t + 1 or values != self.command:
                raise ValueError("unexpected response from C3")
            self.receipt = {"seq": out.seq, "values": values, "at": t}
        else:
            # No candidate was passed to the writer. Veto the simulation now.
            self.receipt = {"withheld_before_commit": t}
        p["actual"] = {
            "intent": seal(p["intent"]),
            "proof": seal(self.receipt),
            "written": allowed,
            "at_ns": ns(t),
            "intact": "pass",
        }
        self.decision = review(p)
        if not allowed:
            self.veto(t, "use_first")
        if self.decision["actual"]["reason"] != "confirmed":
            raise ValueError("unverified simulated first command")
        return out


@contextmanager
def isolated(gate):
    """Change only this process. The earlier experiment keeps its own library."""
    port.platform.cache_clear()
    try:
        with patch.object(port, "LIB", gate):
            yield
    finally:
        port.platform.cache_clear()


def trial(item, side, model, binding, fault):
    c, first = item
    signal = Appointment(side)
    hand = HeldPort(c, frozen(ROOM), "options", revision=502)
    hand.intercept = Suggest(model, signal.register, signal.now)
    hand.lib = gate = LastGate(hand, binding, fault)
    with patch.object(online, "visual", return_value=first[:4]) as camera:
        result = execute(c, hand, "original", 0)
        camera.assert_called_once()
    assert hand.choice == first[4] and signal.when == result["wait"]
    assert gate.packet and gate.decision and gate.at == result["r"] + result["wait"]
    return {
        "lock": binding,
        "side": side,
        "test": fault,
        "sample": gate.sample,
        "command": gate.command,
        "receipt": gate.receipt,
        "record": gate.packet,
        "decision": gate.decision,
        "physical": {k: "" if v is None else str(v) for k, v in result.items()},
    }


def sequence(folder):
    items = pairs(folder)
    for sub in SUBSTEPS:
        group = [x for x in items if x[0][3] == sub][:SAMPLE]
        assert len(group) == SAMPLE
        for i, item in enumerate(group):
            for side in ("early", "late"):
                for fault in FAULTS if i == 0 else ("normal",):
                    yield item, side, fault


def collect(folder, gate):
    if not gate.is_file():
        raise FileNotFoundError(gate)
    model = load(folder)
    cfg = contract() | {"revision": "v2.502"}
    skill, env = components(folder, gate)
    results = []
    with tempfile.TemporaryDirectory(prefix="onset-") as tmp, isolated(gate):
        store = Archive(tmp)
        release = store.publish(cfg, skill)
        for i, (item, side, fault) in enumerate(sequence(folder)):
            binding = prepare(store, release, cfg, skill, env, *item, side, fault)
            results.append(trial(item, side, model, binding, fault))
            if i % 12 == 5:
                print("first use", i + 1, flush=True)
    return results


def audit(folder, batch):
    earlier = {
        (int(r["seed"]), int(r["sub"]), r["condition"]): r
        for r in rows(folder, "slot_live.csv")
        if r["delta"] == "0" and r["condition"] != "absent"
    }
    outcomes = Counter()
    written = passed = 0
    seen = set()
    for (item, side, fault), row in zip(sequence(folder), batch, strict=True):
        c, first = item
        locked, d, p, record = (
            row[k] for k in ("lock", "decision", "physical", "record")
        )
        verify(**locked)
        assert locked["installed"]["memory"] == sha(folder / "offer.json")
        assert locked["installed"]["calibration"] == sha(folder / "camera.json")
        assert locked["binding"]["configure"] == contract() | {"revision": "v2.502"}
        assert locked["installed"]["scenario"] == seal(
            {
                "seed": c[0],
                "sub": c[3],
                "frame": array_digest(first),
                "side": side,
                "test": fault,
                "source": digest(b"634.held.first.frame.replay"),
            }
        )
        run = locked["binding"]["run"]
        assert run == f"held.{c[0]}.{c[3]}.{side}.{fault}" and run not in seen
        seen.add(run)
        assert row["test"] == fault and row["side"] == side
        before = earlier[c[0], c[3], side]
        assert p["seed"] == str(c[0]) and p["sub"] == str(c[3])
        assert p["wait"] == before["planned_cue"] and p["r"] == before["r"]
        t = int(p["r"]) + int(p["wait"])
        command = row["command"]
        assert len(command) == 22 and all(type(v) is int for v in command)
        assert row["sample"]["cue"] == {
            "choice": int(before["proposal"]),
            "ms": int(p["wait"]),
        }
        assert float.fromhex(row["sample"]["load"]["min_n"]) > 0.02
        request = start(
            locked, t, command, row["sample"]["cue"], row["sample"]["load"], fault
        )
        assert (
            request["intent"] == record["intent"]
            and request["first"] == record["first"]
        )
        assert record["actual"]["proof"] == seal(row["receipt"])
        assert review(record) == d and d["first"]["open"]
        assert d["first"]["reason"] == FAULTS[fault]
        assert review(request)["actual"]["reason"] == "unobserved"
        if d["first"]["verdict"] == "pass":
            assert d["actual"]["reason"] == "confirmed"
            assert row["receipt"] == {"seq": t + 1, "values": command, "at": t}
            assert len(d["watch"]) == 1 and record["watch"][0]["at_ns"] == ns(t + 1)
            assert record["watch"][0]["facts"] == {
                "profile": record["first"]["facts"]["profile"]
            }
            written += 1
            if fault == "normal":
                assert d["watch"][0]["reason"] == "ok"
                assert all(p[key] == before[key] for key in p)
                passed += int(p["ok"])
            else:
                assert fault == "withdraw" and d["watch"][0]["reason"] == "revoked"
                assert p["status"] == "use_watch" and int(p["writes"]) == t + 1
        else:
            assert d["actual"]["reason"] == "withheld" and not d["watch"]
            assert row["receipt"] == {"withheld_before_commit": t}
            assert p["status"] == "use_first" and int(p["writes"]) == t
        if fault != "normal":
            assert p["ok"] == "0" and not p["turn"] and not p["stable"]
        outcomes[fault] += 1
    return {
        "framework": PIN,
        "protocol": PROTOCOL,
        "records": len(batch),
        "first_written": written,
        "counts": dict(outcomes),
        "normal_completed": passed,
        "matched_full_runs": outcomes["normal"],
        "replayed_first_image": True,
        "deadline": "simulation tick, not wall time",
        "gate_sha256": batch[0]["lock"]["installed"]["arbiter"],
        "first_reason": FAULTS,
        "inputs": {
            name: sha(folder / name)
            for name in ("slot_live.csv", "offer.json", "camera.json")
        },
    }


def run(folder, gate, check):
    if not __debug__:
        raise RuntimeError("enable assertions")
    if any(sha(ROOT / name) != expected for name, expected in SOURCES.items()):
        raise ValueError("use the recorded Weftlark snapshot for this review")
    path = folder / "use.jsonl.gz"
    if check:
        content = gzip.decompress(path.read_bytes())
        records = [json.loads(line) for line in content.splitlines()]
    else:
        records = collect(folder, gate)
        content = b"".join(canonical(a) + b"\n" for a in records)
    result = audit(folder, records)
    result["records_sha256"] = digest(content)
    report = folder / "use.json"
    if check:
        assert json.loads(report.read_bytes()) == result
    else:
        path.write_bytes(gzip.compress(content, mtime=0))
        report.write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path, nargs="?", default=DEST)
    ap.add_argument(
        "--gate",
        type=Path,
        default=ROOT.parent
        / "Astra-hand/deploy/thumb_gate/target/release/libthumb_gate.so",
    )
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    run(args.folder, args.gate, args.verify)
