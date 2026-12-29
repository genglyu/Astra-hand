"""Validate seed pairing, outcome and review timing before calculating any rates."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
from thumb_attention_stats import read
from thumb_probe import SLOTS
from thumb_probe_data import split
from thumb_probe_live import ADVICE, ARMS, STRESS
from thumb_timing_data import write_csv

OLD = ("outer", "timed", "outer_timed")


def arms(folder, stress):
    active = stress != "normal"
    rows = (
        [r for r in read(folder / "stress.csv") if r["stress"] == stress]
        if active
        else read(folder / "baseline.csv") + read(folder / "main.csv")
    )
    rows += [r for r in read(folder / "shifted.csv") if r["stress"] == stress]
    cases = split("stress", 3) if active else split("test", 32)
    names = ("probe_gate", "probe_full") if active else (*OLD, *ARMS)
    names = (*names, "shifted")
    assert len(rows) == len(names) * len(cases)
    out = {p: [] for p in names}
    for r in rows:
        out[r["policy"]].append(r)
        assert int(r["passed"]) == all(
            int(r[k]) for k in ("safe", "turn", "solo", "stable")
        )
        assert (
            r["closed"] == "1" and int(r["writes"]) + int(r.get("held_ms", 0)) == 1150
        )
        t = int(r["shot"])
        assert 0 <= int(r["frames"]) <= 1 and (t >= 0) == bool(int(r["frames"]))
        if r["policy"] in OLD:
            continue
        assert r["stress"] == stress and t == int(r["last_frame"])
        assert int(r["launched"]) == (r["advice"] != "hold.replan")
        if r["launched"] == "0":
            assert not int(r["passed"])
        if r["ask"] == "-1":
            assert not r["advice"] and r["resume"] == "-1" and r["held_ms"] == "0"
        else:
            assert t == int(r["ask"]) and t in SLOTS and r["advice"] in ADVICE
            assert int(r["resume"]) == t + 11 and r["held_ms"] == "11"
            assert (t == 90) == (r["advice"] in ADVICE[:2])
    for v in out.values():
        assert [
            (r["group"], int(r["seed"]), int(r["substeps"]), r["mode"]) for r in v
        ] == cases
    return out


def compare(tag, which, name, rows, ref):
    hit = np.array([int(r["passed"]) for r in rows])
    dif = np.array([int(r["passed"]) for r in ref]) - hit
    gains = int((dif > 0).sum())
    losses = int((dif < 0).sum())
    p = binomtest(gains, gains + losses).pvalue if gains + losses else 1.0
    counts = Counter(r.get("advice", "") for r in rows)

    def rms(k):
        return (
            round(np.mean([float(r[k]) ** 2 for r in rows]) ** 0.5, 3)
            if k in rows[0]
            else ""
        )

    return {
        "stress": tag,
        "subset": which,
        "policy": name,
        "n": len(rows),
        "passed": hit.sum(),
        "frames": sum(int(r["frames"]) for r in rows),
        "unsafe": sum(r["safe"] == "0" for r in rows),
        "asks": len(rows) - counts[""],
        **{k: counts[k] for k in ADVICE},
        "full_gain": gains,
        "full_loss": losses,
        "paired_p": f"{p:.6g}",
        **{
            k: rms(k)
            for k in ("bias_urad", "bias_residual_urad", "error_urad", "residual_urad")
        },
    }


def report(folder):
    for stress in ("normal", *STRESS):
        out = arms(folder, stress)
        for name, rr in out.items():
            yield compare(stress, "all", name, rr, out["shifted"])
            if stress == "normal":
                for val in (
                    "clean",
                    "mild",
                    "both",
                    "walk",
                    "light/1",
                    "draft/1",
                    "material/1",
                    "mix/1",
                    "light/2",
                    "draft/2",
                ):
                    idx = [
                        i
                        for i, r in enumerate(rr)
                        if val in (r["mode"], r["group"] + "/" + r["substeps"])
                    ]
                    assert len(idx) in (128, 192)
                    yield compare(
                        stress,
                        val,
                        name,
                        [rr[i] for i in idx],
                        [out["shifted"][i] for i in idx],
                    )


def verify_support(folder):
    from thumb_probe_recheck import MODES, work

    extra = read(folder / "absence.csv")
    assert len(extra) == 192
    for (c, tag), r, u in zip(
        work(("absent", "conflict")), extra[::2], extra[1::2], strict=True
    ):
        for x in (r, u):
            assert x["stress"] == tag and int(x["seed"]) == c[1]
            assert x["safe"] == x["closed"] == x["frames"] == "1"
            assert x["ask"] == x["shot"] == "90" and x["resume"] == "101"
            assert x["launched"] == x["passed"] == "0" and x["hint"] == "hold.replan"
    rows = read(folder / "fresh.csv")
    assert len(rows) == 2 * len(work())
    for (case, tag), before, after in zip(work(), rows[::2], rows[1::2], strict=True):
        for r in (before, after):
            assert (r["group"], int(r["seed"]), int(r["substeps"]), r["mode"]) == case
            assert r["stress"] == tag and r["closed"] == "1" and r["writes"] == "1139"
            assert (
                r["ask"] == r["shot"] == "90"
                and r["resume"] == "101"
                and r["frames"] == "1"
            )
            assert int(r["passed"]) == all(
                int(r[k]) for k in ("safe", "turn", "solo", "stable")
            )
        assert before["policy"] == "shifted" and after["policy"] == "recheck"
        assert before["launched"] == "0" and before["advice"] == "hold.replan"
        assert (
            before["last5_min"] == after["last5_min"]
            and before["last5_max"] == after["last5_max"]
        )
        assert int(after["launched"]) == (
            after["hint"] == "support.recheck"
            and 0.12 <= float(after["last5_min"]) <= float(after["last5_max"]) <= 0.155
        )
    for tag in MODES:
        rr = [r for r in rows[1::2] if r["stress"] == tag]
        print(
            tag,
            "launched/passed",
            sum(int(r["launched"]) for r in rr),
            sum(int(r["passed"]) for r in rr),
            len(rr),
        )


def audit(folder):
    pairs = read(folder / "contact.csv")
    out = arms(folder, "normal")
    assert len(pairs) == 144
    for c, r, x in zip(split("test", 6), pairs, out["probe_local"][:144], strict=True):
        assert int(r["seed"]) == c[1] and r["pulse"] == x["pulse"]
    for k in ["release_ms", "impulse_mNs", "rotation180_deg"]:
        diff = np.array(
            [float(r["adaptive_" + k]) - float(r["fixed_" + k]) for r in pairs]
        )
        print(
            k,
            "changed",
            np.count_nonzero(diff),
            "5/50/95%",
            np.percentile(diff, [5, 50, 95]),
            "range",
            diff.min(),
            diff.max(),
        )
    print(
        "max probe displacement urad",
        max(float(r["max_ip_change_urad"]) for r in pairs),
    )
    dt = Counter()
    for x, r in zip(out["shifted"][:144], pairs, strict=True):
        assert x["pulse"] == r["pulse"]
        if x["launched"] == "1" and x["release_ms"]:
            dt[float(x["release_ms"]) - float(r["adaptive_release_ms"])] += 1
    print("observed release shift", dt)
    changed = [r for r in out["shifted"] if int(r["delay"])]
    diffs = []
    for x, r in zip(changed, read(folder / "unshifted.csv"), strict=True):
        assert x["seed"] == r["seed"] and x["pulse"] == r["pulse"]
        diffs.append(float(x["release_ms"]) - float(r["release_ms"]))
    print("all delayed release shifts", Counter(diffs))
    for k in ["ask", "pulse", "action", "advice", "delay"]:
        print(k, Counter(r[k] for r in out["shifted"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    audit(args.folder)
    verify_support(args.folder)
    table = list(report(args.folder))
    path = args.folder / "summary.csv"
    if args.check:
        assert [{k: str(v) for k, v in row.items()} for row in table] == read(path)
    else:
        write_csv(path, table)
