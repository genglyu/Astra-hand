"""True image-in-the-loop trials, paired baselines and portable observation traces."""

import argparse
import json
import platform
import time
from collections import Counter
from pathlib import Path

import mujoco as mj
import numpy as np
from hand import ROOT
from pen_judge import EDGE, Trial
from pen_lab import BASE, WORK
from pen_protocol import GROUPS, TEST, checksum, dump, save

CONDS = ("adaptive", "reset", "swap", "fixed_turn", "occluded", "blur")
ALTERNATES = CONDS[3:]
NAMES = ("infer_", "refine_")


def load(name):
    return dict(np.load(WORK / (name + ".npz"), allow_pickle=False))


def combine(held="closed2", turn="turn", follow=None):
    memory = load("stage2")
    cycles = load(turn)
    for key in set(memory) & set(cycles):
        assert np.array_equal(memory[key], cycles[key]), key
    net = {**memory, **cycles}
    if held:
        alt = load(held)
        for key, val in alt.items():
            if key.startswith(NAMES):
                net["held_" + key] = val
            elif key.startswith(("grip_", "enter_")):
                net[key] = val
            else:
                assert np.array_equal(net[key], val), key
    if follow:
        assert held
        att = load(follow)
        assert all(k.startswith("follow_") for k in att)
        net.update(att)
    return net


def freeze(held="closed2", turn="turn", path=EDGE, follow=None):
    net = combine(held, turn, follow)
    np.savez_compressed(path, **net)
    counts = {}
    for key, n in net.items():
        if key.endswith("_layers"):
            name = key.removesuffix("_layers")
            counts[name] = sum(
                net[f"{name}_{t}{i}"].size for t in ("w", "b") for i in range(int(n))
            )
    identity = {
        "model": path.name,
        "sha256": checksum(path),
        "seed_prior": checksum(ROOT / "models/spin_feedback.npz"),
        "epochs": {k: int(v) for k, v in net.items() if k.endswith("_epoch")},
        "trainable": counts,
        "parameters": sum(counts.values()),
        "bytes": path.stat().st_size,
        "expanded_arrays_bytes": sum(v.nbytes for v in net.values()),
        "runtime": "NumPy on CPU. Rendering and physics external.",
    }
    BASE.mkdir(parents=True, exist_ok=True)
    dump(BASE / (path.stem + ".json"), identity)
    print(json.dumps(identity, indent=2))


def weights(net, condition):
    if condition != "fixed_turn":
        return net
    alt = net.copy()
    for name in ("w", "b"):
        key = f"turn_{name}{int(net['turn_layers']) - 1}"
        alt[key] = np.zeros_like(net[key])
    return alt


def signed(row, sign):
    g, c, mu, f = row["z"]
    return [g, sign * c, mu, f]


def jobs(case, condition, first):
    if condition in ALTERNATES and (
        case["pair"] >= 24 or case["group"] not in ("opposite", "mixed")
    ):
        return
    for sign in (-1, 1):
        if condition == "reset":
            yield sign, 1, None
            yield sign, 2, None
        elif condition == "swap":
            yield sign, 1, first[case["group"], case["pair"], -sign]
        else:
            for i in range(3):
                yield sign, i, None


def records(dst, condition):
    path = dst / condition / "results.jsonl"
    return (
        [json.loads(v) for v in path.read_text().splitlines()] if path.exists() else []
    )


def evaluate(model, cond, groups=None, folder=TEST, source=None):
    src = source if source is not None else folder / "protocol.json"
    manifest = json.loads(src.read_text())
    dest = folder / cond
    dest.mkdir(parents=True, exist_ok=True)
    cfg = dest / "config.json"
    meta = {
        "model_sha256": checksum(model),
        "protocol_sha256": checksum(src),
        "policy_sha256": checksum(ROOT / "scripts/pen_policy.py"),
        "vision_sha256": checksum(ROOT / "scripts/spin_camera.py"),
        "driver_sha256": checksum(ROOT / "scripts/pen_judge.py"),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "mujoco": mj.__version__,
    }
    if cfg.exists():
        assert json.loads(cfg.read_text()) == meta, "Refusing to mix test versions"
    else:
        dump(cfg, meta)
    net = weights(dict(np.load(model)), cond)
    engine = Trial(net)
    first = (
        {
            (r["group"], r["pair"], r["sign"]): r["memory_out"]
            for r in records(folder, "adaptive")
            if r["index"] == 0
        }
        if cond == "swap"
        else {}
    )
    start = time.monotonic()
    num = 0
    try:
        for group in groups or GROUPS:
            res = dest / (group + ".jsonl")
            inp = dest / (group + ".npz")
            plan = [r for r in manifest["cases"] if r["group"] == group]
            if cond in ALTERNATES and group not in ("opposite", "mixed"):
                continue
            if (
                res.exists()
                and inp.exists()
                and len(res.read_text().splitlines())
                == sum(len(list(jobs(c, cond, first))) for c in plan)
            ):
                print("cached", cond, group, flush=True)
                continue
            samples = []
            with (dest / (group + ".partial")).open("w") as f:
                for case in plan:
                    k = case["pair"]
                    old = {}
                    hashes = {}
                    for sign, i, prev in jobs(case, cond, first):
                        m = prev if cond in ("swap", "reset") else old.get(sign)
                        z = signed(case, sign)
                        x = np.asarray(case["x"][i])
                        mode = cond if cond in ("blur", "occluded") else "rgb"
                        raw = cond == "adaptive" and k == 0
                        metrics, trace = engine.run(
                            z,
                            x,
                            case["seeds"][i],
                            m,
                            mode=mode,
                            frames=raw,
                            pre_ms=case["pre_ms"][i],
                        )
                        metrics.update(
                            group=group, pair=k, sign=sign, index=i, z=z, mode=cond
                        )
                        num += 1
                        if cond not in ("swap", "reset"):
                            old[sign] = metrics["memory_out"]
                        if not case["pre_ms"][i]:
                            key = metrics["initial_frame"]
                            if i == 0 or cond == "reset":
                                key += ":" + metrics["initial_command"]
                            if sign == -1:
                                hashes[i] = key
                            else:
                                assert hashes[i] == key, (
                                    "Initial appearance or fresh action differs"
                                )
                        if raw:
                            np.savez_compressed(
                                dest / f"sample_{group}_{sign:+d}_{i}.npz", **trace
                            )
                        f.write(json.dumps(metrics, allow_nan=False) + "\n")
                        samples.append((trace["pixels"], trace["encoders"]))
                    if (k + 1) % 10 == 0 or k == len(plan) - 1:
                        print(
                            cond,
                            group,
                            k + 1,
                            "rollouts",
                            num,
                            "seconds",
                            round(time.monotonic() - start, 1),
                            flush=True,
                        )
                f.flush()
            if samples:
                px, en = zip(*samples, strict=True)
                np.savez_compressed(inp, pixels=np.stack(px), encoders=np.stack(en))
                (dest / (group + ".partial")).replace(res)
            else:
                (dest / (group + ".partial")).unlink()
            (dest / "results.jsonl").write_text(
                "".join(
                    (dest / (g + ".jsonl")).read_text()
                    for g in GROUPS
                    if (dest / (g + ".jsonl")).exists()
                )
            )
    finally:
        engine.close()


def table(rows):
    return {(r["group"], r["pair"], r["sign"], r["index"]): r for r in rows}


def report(folder=TEST):
    sources = {c: table(records(folder, c)) for c in CONDS}
    base = sources["adaptive"]
    report = {}
    for group in GROUPS:
        n = len({k[1] for k in base if k[0] == group})
        if not n:
            continue
        out = report[group] = {}
        for cond, which in sources.items():
            keys = sorted({k[:3] for k in which if k[0] == group})
            if not keys:
                continue
            result = out[cond] = {"sessions": len(keys)}
            if cond == "swap":
                result["attempt2"] = sum(which[(*k, 1)]["success"] for k in keys)
                continue
            rr = [
                [
                    (base if cond == "reset" and i == 0 else which)[(*k, i)]
                    for i in range(3)
                ]
                for k in keys
            ]
            for metric in ["success", "five", "slip"]:
                ok = np.array([[r[metric] for r in seq] for seq in rr])
                result[metric] = ok.sum(0).tolist()
                if metric == "slip":
                    continue
                cumulative = np.logical_or.accumulate(ok, axis=1)
                result[metric + "_within"] = cumulative.sum(0).tolist()
                result[metric + "_both"] = (
                    cumulative.reshape(-1, 2, 3).all(1).sum(0).tolist()
                )
                result[metric + "_by_sign"] = {
                    str(sg): cumulative[[k[2] == sg for k in keys]].sum(0).tolist()
                    for sg in (-1, 1)
                }
            if "hop" in rr[0][0]:
                for key in ("recaught", "hop", "hop_five", "hop_success"):
                    ok = np.array([[r[key] for r in seq] for seq in rr])
                    cumulative = np.logical_or.accumulate(ok, axis=1)
                    result[key] = ok.sum(0).tolist()
                    result[key + "_within"] = cumulative.sum(0).tolist()
                    result[key + "_both"] = (
                        cumulative.reshape(-1, 2, 3).all(1).sum(0).tolist()
                    )
            result["failures"] = dict(
                Counter(
                    r["reasons"][0] for seq in rr for r in seq[1:] if not r["success"]
                )
            )
            error = np.array(
                [[abs(r["memory_out"] - r["z"][1]) for r in seq] for seq in rr]
            )
            result["mae_mm"] = error.mean(0).tolist()
            result["median_error_mm"] = np.median(error, axis=0).tolist()
            result["p90_error_mm"] = np.percentile(error, 90, axis=0).tolist()
            result["sign"] = (
                np.array([[r["memory_out"] * r["z"][1] > 0 for r in seq] for seq in rr])
                .sum(0)
                .tolist()
            )
            result["mean_valid_frames"] = float(
                np.mean([r["accepted"] for seq in rr for r in seq])
            )
            result["overlap_at_start"] = sum(
                r["initial_depth_mm"] >= 1.0e-4 for seq in rr for r in seq
            )
            if cond == "adaptive":
                result["first_success_index"] = next(
                    (
                        k[1]
                        for k in keys
                        if all(
                            any(base[(k[0], k[1], sg, i)]["success"] for i in (1, 2))
                            and not base[(k[0], k[1], sg, 0)]["success"]
                            for sg in (-1, 1)
                        )
                    ),
                    None,
                )
        if "reset" in out:
            delta = []
            direct = []
            for p in range(n):
                paired = []
                for sign in (-1, 1):

                    def passed(ds, group=group, p=p, sign=sign):
                        return int(
                            any(
                                (base if not i else sources[ds])[(group, p, sign, i)][
                                    "success"
                                ]
                                for i in range(3)
                            )
                        )

                    paired.append(passed("adaptive") - passed("reset"))
                    direct.append(
                        int(base[group, p, sign, 1]["success"])
                        - int(sources["reset"][group, p, sign, 1]["success"])
                    )
                delta.append(np.mean(paired))
            rng = np.random.default_rng(87943)
            ci = np.percentile(rng.choice(delta, (5000, n)).mean(1), [2.5, 97.5])
            out["paired_gain"] = {
                "within_3": float(np.mean(delta)),
                "by_pair_bootstrap_95": ci.tolist(),
                "attempt_2": float(np.mean(direct)),
            }
        print(
            group,
            out["adaptive"]["success"],
            out["adaptive"]["success_within"],
            "reset",
            out.get("reset", {}).get("success_within"),
            flush=True,
        )
    dump(folder / "metrics.json", report)
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=("freeze", "all", "summary", "manifest", *CONDS))
    ap.add_argument("--model", type=Path, default=EDGE)
    ap.add_argument("--closed", default="closed2")
    ap.add_argument("--follow")
    ap.add_argument("--turn", default="turn")
    ap.add_argument("--folder", type=Path, default=TEST)
    ap.add_argument("--group", choices=GROUPS, action="append")
    opt = ap.parse_args()
    if opt.command == "freeze":
        freeze(opt.closed, opt.turn, opt.model, opt.follow)
    elif opt.command == "manifest":
        save(opt.folder)
    elif opt.command == "summary":
        report(opt.folder)
    else:
        if not (opt.folder / "protocol.json").exists():
            save(opt.folder)
        for c in CONDS if opt.command == "all" else (opt.command,):
            evaluate(opt.model, c, opt.group, opt.folder)
            report(opt.folder)
