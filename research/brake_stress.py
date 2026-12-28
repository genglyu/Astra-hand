"""Recapture all highlighted speed vetoes and their opposite-weight partners.

The normal controller still receives simulator velocities. Angle-only decisions
are recomputed from a compact copy of the inputs after each physical run.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
DEFAULT = ROOT / "reports/timing/brake/stress.json"
RUNS = (
    "desk",
    "forget",
    "slow",
    "pulse",
    "stop",
    "grips/nominal",
    "response/adaptive",
    "response/calibrate",
    "response/lead",
    "response/relieve",
)


def spin_summary(row):
    return [
        {
            k: e[k]
            for k in (
                "t",
                "side",
                "probe_ms",
                "brake_speed",
                "brake_load_mrad",
                "retained",
            )
        }
        for e in row["events"]
        if e["state"] == "spin"
    ]


def select(source):
    d = {}
    for run in RUNS:
        folder = source / run
        cfg = json.loads((folder / "protocol.json").read_text())
        rows = list(
            map(json.loads, (folder / "results.jsonl").read_text().splitlines())
        )
        assert cfg.pop("cases") == [r["case"] for r in rows]
        high = [
            r["id"]
            for r in rows
            if any(e["brake_speed"] >= 0.28 for e in spin_summary(r))
        ]
        chosen = sorted(set(high + [i ^ 1 for i in high]))
        assert all(
            rows[j]["id"] == j and rows[j]["case"]["sign"] == 2 * (j % 2) - 1
            for j in chosen
        )
        d[run] = {
            "cfg": cfg,
            "veto": high,
            "plans": [
                {"id": i, "case": rows[i]["case"], "old": spin_summary(rows[i])}
                for i in chosen
            ],
        }
    assert sum(len(v["veto"]) for v in d.values()) == 22
    return d


def rerun(data, out):
    import pick_check
    from desk_evidence import protocol
    from desk_resume import options
    from desk_trial import run

    for kind, study in data.items():
        seed, sizes = protocol(kind)
        where = out / kind
        cfg = study["cfg"] | {"cases": pick_check.cases(seed, sizes)}
        opt = options(kind, where, cfg)
        selected = [(s["id"], s["case"]) for s in study["plans"]]
        assert all(cfg["cases"][i] == case for i, case in selected)
        if (where / "results.jsonl").exists():
            current = list(
                map(json.loads, (where / "results.jsonl").read_text().splitlines())
            )
            assert selected == [(r["id"], r["case"]) for r in current]
            print(kind, "verified existing episode IDs", flush=True)
            continue
        if where.exists():
            raise FileExistsError(
                f"Unfinished recording in {where}. Choose a fresh output."
            )
        where.mkdir(parents=True)
        opt.samples = False
        opt.record = len(cfg["cases"])
        print(kind, [i for i, _ in selected], flush=True)
        (where / "protocol.json").write_text(json.dumps(cfg, indent=2) + "\n")
        rows = run(opt, selected, 0, opt.moving)
        assert selected == [(r["id"], r["case"]) for r in rows]
        (where / "part0.jsonl").rename(where / "results.jsonl")
        for prev, row in zip(study["plans"], rows, strict=True):
            events = spin_summary(row)
            print(
                kind,
                row["id"],
                "same brake",
                events == prev["old"],
                "speed veto",
                any(e["brake_speed"] >= 0.28 for e in events),
                flush=True,
            )


def audit_selected(data, out):
    """Re-integrate the fixed subset while keeping original scenario numbers."""
    import mujoco as mj
    from hand_audit import build, checksum, dump, replay

    reports = []
    for name, study in data.items():
        folder = out / name
        cfg = json.loads((folder / "protocol.json").read_text())
        cases = cfg.pop("cases")
        assert cfg == study["cfg"]
        rows = list(
            map(json.loads, (folder / "results.jsonl").read_text().splitlines())
        )
        moving = any("disturbance" in c for c in cases)
        m = build(visual=True, moving=moving)
        d = mj.MjData(m)
        defaults = (m.actuator_gainprm.copy(), m.actuator_biasprm.copy())
        for plan, row in zip(study["plans"], rows, strict=True):
            i, c = plan["id"], plan["case"]
            assert i == row["id"] and c == row["case"] == cases[i]
            path = folder / f"{c['group']}_{c['pair']}_{c['sign']:+d}.npz"
            result = replay(m, d, defaults, row, path)
            assert result["turns_scored"] == len(spin_summary(row))
            reports.append({"study": name, **result})
            print(
                name,
                i,
                result["duration_ms"],
                max(result["max_error"].values()),
                flush=True,
            )
    assert len(reports) == 44
    dump(
        out / "audit.json",
        {
            "version": mj.__version__,
            "world": checksum(ROOT / "scripts/pick_world.py"),
            "cases": reports,
            "total_ms": sum(r["duration_ms"] for r in reports),
            "gravity": m.opt.gravity.tolist(),
            "timestep": m.opt.timestep,
        },
    )


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT / "outputs/research/brake-stress")
    p.add_argument("--cases", type=Path, default=DEFAULT)
    p.add_argument("--select", type=Path)
    p.add_argument("--run", action="store_true")
    p.add_argument("--audit", action="store_true")
    o = p.parse_args()
    if o.select:
        o.cases.write_text(
            json.dumps(select(o.select), indent=2, allow_nan=False) + "\n"
        )
    data = json.loads(o.cases.read_text())
    print(
        "selected",
        sum(len(s["plans"]) for s in data.values()),
        hashlib.sha256(o.cases.read_bytes()).hexdigest(),
        flush=True,
    )
    if o.run:
        rerun(data, o.out)
    if o.audit:
        audit_selected(data, o.out)


if __name__ == "__main__":
    main()
